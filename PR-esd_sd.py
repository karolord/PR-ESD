import os 
import torch
import sys
import random
from tqdm.auto import tqdm
from safetensors.torch import save_file
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
import argparse

sys.path.append('.')
from utils.sd_utils import esd_sd_call
StableDiffusionPipeline.__call__ = esd_sd_call


def load_sd_models(basemodel_id="CompVis/stable-diffusion-v1-4", torch_dtype=torch.bfloat16, device='cuda:0'):
    
    base_unet = UNet2DConditionModel.from_pretrained(basemodel_id, subfolder="unet").to(device, torch_dtype)
    base_unet.requires_grad_(False)
    
    esd_unet = UNet2DConditionModel.from_pretrained(basemodel_id, subfolder="unet").to(device, torch_dtype)
    pipe = StableDiffusionPipeline.from_pretrained(basemodel_id, unet=base_unet, torch_dtype=torch_dtype, use_safetensors=True).to(device)
    
    return pipe, base_unet, esd_unet

def get_esd_trainable_parameters(esd_unet, train_method='esd-x'):
    esd_params = []
    esd_param_names = []
    for name, module in esd_unet.named_modules():
        if module.__class__.__name__ in ["Linear", "Conv2d", "LoRACompatibleLinear", "LoRACompatibleConv"]:
            if train_method == 'esd-x' and 'attn2' in name:
                for n, p in module.named_parameters():
                    esd_param_names.append(name+'.'+n)
                    esd_params.append(p)
                    
            if train_method == 'esd-u' and ('attn2' not in name):
                for n, p in module.named_parameters():
                    esd_param_names.append(name+'.'+n)
                    esd_params.append(p)
                    
            if train_method == 'esd-all' :
                for n, p in module.named_parameters():
                    esd_param_names.append(name+'.'+n)
                    esd_params.append(p)
                    
            if train_method == 'esd-x-strict' and ('attn2.to_k' in name or 'attn2.to_v' in name):
                for n, p in module.named_parameters():
                    esd_param_names.append(name+'.'+n)
                    esd_params.append(p)

    return esd_param_names, esd_params
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                    prog = 'TrainESD for SDv1.4',
                    description = 'Finetuning stable-diffusion to erase the concepts')
    # NEW: paraphrase / indirect minibatch options
    parser.add_argument('--paraphrase_json', type=str, default=None,
                        help='Path to JSON list of paraphrase prompts used for training minibatches')
    parser.add_argument('--indirect_json', type=str, default=None,
                        help='Optional JSON list of indirect prompts to mix in')
    parser.add_argument('--batch_paras', type=int, default=4,
                        help='Number of paraphrase/indirect prompts per iteration (mini-batch)')
    parser.add_argument('--mix_ind_prob', type=float, default=0.25,
                    help='Probability that a sampled prompt comes from indirect_json (if provided)')

    parser.add_argument('--erase_concept', help='concept to erase', type=str, required=True)
    parser.add_argument('--erase_from', help='target concept to erase from', type=str, required=False, default = None)
    parser.add_argument('--num_inference_steps', help='number of inference steps for diffusion model', type=int, required=False, default=50)
    parser.add_argument('--guidance_scale', help='guidance scale to run inference for diffusion model', type=float, required=False, default=3)
    
    parser.add_argument('--train_method', help='Type of method (esd-x, esd-u, esd-a, esd-x-strict)', type=str, required=True)
    parser.add_argument('--iterations', help='Number of iterations', type=int, default=200)
    parser.add_argument('--lr', help='Learning rate', type=float, default=5e-5)
    parser.add_argument('--negative_guidance', help='Negative guidance value', type=float, required=False, default=2)
    parser.add_argument('--save_path', help='Path to save model', type=str, default='esd-models/sd/')
    parser.add_argument('--device', help='cuda device to train on', type=str, required=False, default='cuda:0')

    args = parser.parse_args()
    
    
    # NEW: load paraphrase pools (optional)
    paras = []
    inds  = []
    if args.paraphrase_json and os.path.exists(args.paraphrase_json):
        import json
        with open(args.paraphrase_json, 'r', encoding='utf-8') as f:
            paras = json.load(f)
    if args.indirect_json and os.path.exists(args.indirect_json):
        import json
        with open(args.indirect_json, 'r', encoding='utf-8') as f:
            inds = json.load(f)

    def sample_prompts(k):
        if not paras and not inds:
            # fallback: just repeat the explicit concept (vanilla ESD)
            return [erase_concept] * k
        out = []
        for _ in range(k):
            use_ind = (inds and random.random() < args.mix_ind_prob)
            out.append(random.choice(inds if use_ind else paras))
        return out

    
    

    erase_concept = args.erase_concept
    erase_concept_from = args.erase_from

    num_inference_steps = args.num_inference_steps
    
    guidance_scale = args.guidance_scale
    negative_guidance = args.negative_guidance
    train_method=args.train_method
    iterations = args.iterations
    batchsize = 1
    height=width=1024
    lr = args.lr
    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)
    device = args.device
    torch_dtype = torch.bfloat16
    
    criteria = torch.nn.MSELoss()

    pipe, base_unet, esd_unet = load_sd_models(basemodel_id="CompVis/stable-diffusion-v1-4", torch_dtype=torch_dtype, device=device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler.set_timesteps(num_inference_steps)

    esd_param_names, esd_params = get_esd_trainable_parameters(esd_unet, train_method=train_method)
    optimizer = torch.optim.Adam(esd_params, lr=lr)

    with torch.no_grad():
        # get prompt embeds
        erase_embeds, null_embeds = pipe.encode_prompt(prompt=erase_concept,
                                                       device=device,
                                                       num_images_per_prompt=batchsize,
                                                       do_classifier_free_guidance=True,
                                                       negative_prompt='')
                                                 
        erase_embeds = erase_embeds.to(device)
        null_embeds = null_embeds.to(device)
        
        timestep_cond = None
        if pipe.unet.config.time_cond_proj_dim is not None:
            guidance_scale_tensor = torch.tensor(guidance_scale - 1).repeat(batchsize)
            timestep_cond = pipe.get_guidance_scale_embedding(
                guidance_scale_tensor, embedding_dim=pipe.unet.config.time_cond_proj_dim
            ).to(device=device, dtype=torch_dtype)
        
        if erase_concept_from is not None:
            erase_from_embeds, _ = pipe.encode_prompt(prompt=erase_concept_from,
                                                                device=device,
                                                                num_images_per_prompt=batchsize,
                                                                do_classifier_free_guidance=False,
                                                                negative_prompt="",
                                                                )
            erase_from_embeds = erase_from_embeds.to(device)
    
    
    pbar = tqdm(range(iterations), desc='Training ESD')
    losses = []
    for iteration in pbar:
        optimizer.zero_grad()

        # --- sample a minibatch of prompts (paraphrase/indirect or fallback to explicit) ---
        cur_prompts = sample_prompts(args.batch_paras)

        # --- pick a random partial diffusion step + reuse same latent xt across batch ---
        pipe.unet = base_unet
        run_till_timestep = random.randint(0, num_inference_steps - 1)
        run_till_timestep_scheduler = pipe.scheduler.timesteps[run_till_timestep]
        seed = random.randint(0, 2**15)
        with torch.no_grad():
            xt = pipe(
                cur_prompts[0] if erase_concept_from is None else (erase_concept_from),
                num_images_per_prompt=batchsize,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                run_till_timestep=run_till_timestep,
                generator=torch.Generator().manual_seed(seed),
                output_type='latent',
                height=height,
                width=width,
            ).images

        # --- teacher targets for each prompt in the minibatch ---
        with torch.no_grad():
            teacher_terms = []
            for ptxt in cur_prompts:
                # encode text
                e_embeds, _null = pipe.encode_prompt(
                    prompt=ptxt,
                    device=device,
                    num_images_per_prompt=batchsize,
                    do_classifier_free_guidance=True,
                    negative_prompt=''
                )
                e_embeds = e_embeds.to(device)
                # teacher predictions
                noise_pred_erase = pipe.unet(
                    xt,
                    run_till_timestep_scheduler,
                    encoder_hidden_states=e_embeds,
                    timestep_cond=timestep_cond,
                    cross_attention_kwargs=None,
                    added_cond_kwargs=None,
                    return_dict=False,
                )[0]
                noise_pred_null = pipe.unet(
                    xt,
                    run_till_timestep_scheduler,
                    encoder_hidden_states=null_embeds,  # computed once above already
                    timestep_cond=timestep_cond,
                    cross_attention_kwargs=None,
                    added_cond_kwargs=None,
                    return_dict=False,
                )[0]
                # effective teacher target
                target = noise_pred_erase - (negative_guidance * (noise_pred_erase - noise_pred_null))
                teacher_terms.append((e_embeds, target))

        # --- student prediction & loss (average over minibatch) ---
        pipe.unet = esd_unet
        loss_accum = 0.0
        for (e_embeds, target) in teacher_terms:
            noise_pred_esd_model = pipe.unet(
                xt,
                run_till_timestep_scheduler,
                encoder_hidden_states=e_embeds,
                timestep_cond=timestep_cond,
                cross_attention_kwargs=None,
                added_cond_kwargs=None,
                return_dict=False,
            )[0]
            loss_accum = loss_accum + criteria(noise_pred_esd_model, target)

        loss = loss_accum / max(1, len(teacher_terms))
        loss.backward()
        losses.append(loss.item())
        pbar.set_postfix(esd_loss=loss.item(), timestep=run_till_timestep)
        optimizer.step()

    
    esd_param_dict = {}
    for name, param in zip(esd_param_names, esd_params):
        esd_param_dict[name] = param
    if erase_concept_from is None:
        erase_concept_from = erase_concept
        
    save_file(esd_param_dict, f"{save_path}/esd-{erase_concept.replace(' ', '_')}-from-{erase_concept_from.replace(' ', '_')}-{train_method.replace('-','')}.safetensors")

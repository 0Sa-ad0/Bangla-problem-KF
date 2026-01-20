#!/usr/bin/env python3
"""
Direct RVC Inference Script
Bypasses the WebUI and runs inference directly
"""
import sys
import os
import torch
import numpy as np
import soundfile as sf
import librosa

# Add RVC to path
sys.path.append('/home/saad/Videos/Bangla-problem-KF/rvc')

from infer.lib.infer_pack.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)
from infer.modules.vc.pipeline import Pipeline

def load_model(model_path, device='cpu'):
    """Load the RVC model"""
    print(f"Loading model: {model_path}")
    cpt = torch.load(model_path, map_location=device)
    
    tgt_sr = cpt["config"][-1]
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk
    
    if_f0 = cpt.get("f0", 1)
    version = cpt.get("version", "v1")
    
    if version == "v1":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=False)
        else:
            net_g = SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
    elif version == "v2":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=False)
        else:
            net_g = SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
    
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval().to(device)
    
    return net_g, tgt_sr, if_f0, version

def convert_audio(
    input_path,
    output_path,
    model_path,
    index_path,
    pitch_shift=0,
    index_rate=0.5,
    device='cpu'
):
    """Convert audio using RVC"""
    
    # Load model
    net_g, tgt_sr, if_f0, version = load_model(model_path, device)
    
    # Load audio
    print(f"Loading audio: {input_path}")
    audio, sr = librosa.load(input_path, sr=16000, mono=True)
    
    # Create pipeline
    print("Creating inference pipeline...")
    pipeline = Pipeline(tgt_sr, device)
    
    # Load embedder (hubert)
    from fairseq import checkpoint_utils
    models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
        ["/home/saad/Videos/Bangla-problem-KF/rvc/assets/hubert/hubert_base.pt"],
        suffix="",
    )
    hubert_model = models[0].to(device)
    hubert_model.eval()
    
    # Run inference
    print("Running inference...")
    audio_opt = pipeline.pipeline(
        hubert_model,
        net_g,
        0,  # speaker id
        audio,
        pitch_shift,
        "rmvpe",  # f0 method
        index_path,
        index_rate,
        if_f0,
        0.25,  # filter_radius
        tgt_sr,
        0,  # resample_sr
        0.75,  # rms_mix_rate
        version,
        0.33,  # protect
        0.5,  # hop_length
    )
    
    # Save output
    print(f"Saving to: {output_path}")
    sf.write(output_path, audio_opt, tgt_sr)
    print("✅ Conversion complete!")

if __name__ == "__main__":
    convert_audio(
        input_path="/home/saad/Videos/Bangla-problem-KF/bangla_tts_output.wav",
        output_path="/home/saad/Videos/Bangla-problem-KF/rvc_output.wav",
        model_path="/home/saad/Videos/Bangla-problem-KF/G_200.pth",
        index_path="/home/saad/Videos/Bangla-problem-KF/khalid_farhan.0.index",
        pitch_shift=-12,  # Try lowering pitch significantly
        index_rate=0.5,
        device='cpu'
    )

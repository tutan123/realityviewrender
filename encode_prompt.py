"""Optional CPU-only prompt encoding from a *local* Wan2.1 Diffusers model."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, UMT5EncoderModel


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wan',type=Path,help='parent folder containing text_encoder and tokenizer')
    parser.add_argument('prompt')
    parser.add_argument('--out',type=Path,default=Path('prompt.npy'))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(str(args.wan/'tokenizer'),local_files_only=True)
    model = UMT5EncoderModel.from_pretrained(str(args.wan/'text_encoder'),local_files_only=True,
                                             torch_dtype=torch.bfloat16,use_safetensors=True).eval()
    token = tokenizer(' '.join(args.prompt.split()),max_length=512,truncation=True,
                      add_special_tokens=True,return_tensors='pt')
    hidden = model(input_ids=token.input_ids,attention_mask=token.attention_mask).last_hidden_state
    result = hidden[0].float().numpy()
    if result.shape[1] != 4096 or not np.isfinite(result).all():
        raise ValueError('Invalid UMT5 output')
    np.save(args.out,result,allow_pickle=False)
    print(args.out,result.shape)


if __name__ == '__main__':
    main()

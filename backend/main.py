import base64
import os
from typing import List
from uuid import uuid4
from click import prompt
import modal

import requests
from pydantic import BaseModel

app = modal.App("music-generator")

image = (
  modal.Image.debian_slim()
    .apt_install("git", "ffmpeg")
    .pip_install_from_requirements("requirements.txt")
    .run_commands(["git clone https://github.com/ace-step/ACE-Step.git /tmp/ACE-Step", "cd /tmp/ACE-Step && pip install ."])
    .add_local_python_source("prompts")
)

model_volume = modal.Volume.from_name("ace-step-volume", create_if_missing=True)
llm_volume = modal.Volume.from_name("qwen-hf-cache", create_if_missing=True)

class AudioGenerationBase(BaseModel):
  audio_duration: float = 120.0,
  seed: int = -1
  infer_step: int = 60,
  guidance_scale: int =15,
  instrumental: bool = False

class GenerateFromDescriptionRequest(AudioGenerationBase):
  full_described_song: str

class GenerateWithCustomLyricsRequest(AudioGenerationBase):
  prompt: str
  lyrics: str

class GenerateWithDescribedLyricsRequest(AudioGenerationBase):
  prompt: str
  described_lyrics: str

class GenerateMusicResponseS3(BaseModel):
  s3_keys: str
  s3_cover_image_keys: str
  categories: List[str]

  audio_data: str

class GenerateMusicResponse(BaseModel):
  audio_data: str

@app.cls(
  image=image,
  volumes={"/models": model_volume, "/.cache/hugging_face": llm_volume},
  scaledown_window=15,
  gpu="L4"
)
class MusicGenServer:
  @modal.enter()
  def load_model(self):
    from acestep.pipeline_ace_step import ACEStepPipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from diffusers import AutoPipelineForText2Image
    import torch

    # Music Generator Model
    self.music_model = ACEStepPipeline(
      checkpoint_dir="/models",
      dtype="bfloat16",
      torch_compile=False,
      cpu_offload=False,
      overlapped_decode=False
    )

    # Large Language Model
    model_id = "Qwen/Qwen2-7B-Instruct"
    self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    self.llm_model = AutoModelForCausalLM.from_pretrained(
      model_id,
      torch_dtype="auto",
      device_map="auto"
    )

    # Stabilizer model (Thumbnail generation)
    self.pipe = AutoPipelineForText2Image.from_pretrained(
      "stabilityai/sdxl-turbo", 
      torch_dtype=torch.float16,
      variant="fp16"
    )
  
  def generate_prompt(self, description: str):
    # Insert description into template
    # Run LLM and return a prompt
    pass

  @modal.fastapi_endpoint(method="POST")
  def generate_from_description(self, request: GenerateFromDescriptionRequest) -> GenerateMusicResponseS3:
    # Generate a prompt
    # Generate lyrics
    pass

  @modal.fastapi_endpoint(method="POST")
  def generate_with_lyrics(self, request: GenerateWithCustomLyricsRequest) -> GenerateMusicResponseS3:
    
    pass

  @modal.fastapi_endpoint(method="POST")
  def generate_with_described_lyrics(self, request: GenerateWithDescribedLyricsRequest) -> GenerateMusicResponseS3:
    # Generate lyrics
    pass

  @modal.fastapi_endpoint(method="POST")
  def generate(self) -> GenerateMusicResponse:
    output_dir = "/tmp/outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{uuid4()}.wav")

    self.music_model(
      prompt = "Korean pop music, bright energetic electronic music, catchy melody, female vocals",
      lyrics = """[intro][intro]
          [chorus]
          We're goin' up, up, up, it's our moment
          You know together we're glowing
          Gonna be, gonna be golden
          Oh, up, up, up with our voices
          영원히 깨질 수 없는
          Gonna be, gonna be golden""",
      audio_duration=30,
      infer_step=60,
      guidance_scale=15,
      save_path=output_path
    )

    with open(output_path, "rb") as f:
      audio_bytes = f.read()

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    os.remove(output_path)

    return GenerateMusicResponse(audio_data=audio_b64)

@app.local_entrypoint()
def main():
  server = MusicGenServer()
  endpoint_url = server.generate.get_web_url()

  response = requests.post(endpoint_url)
  response.raise_for_status()
  result = GenerateMusicResponse(**response.json())

  audio_bytes = base64.b64decode(result.audio_data)
  output_filename = "generated.wav"

  with open(output_filename, "wb") as f:
    f.write(audio_bytes)

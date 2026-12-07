import io
import fastapi
import pydantic
import scipy
import transformers
import torch
from pydub import AudioSegment

from config import *

tokenizers = {}
models = {}

for lang in LanguageModel:
	tokenizers[lang.value] = transformers.AutoTokenizer.from_pretrained('./data/tokenizer/facebook/mms-tts-' + lang.name)
	models[lang.value] = transformers.VitsModel.from_pretrained('./data/model/facebook/mms-tts-' + lang.name)


class SynthesizeRequest(pydantic.BaseModel):
	language: LanguageModel
	text: str

class SynthesizeResponse(fastapi.Response):
	media_type = 'audio/mpeg' # Changed to MP3 for faster loading over slow networks


app = fastapi.FastAPI()


@app.post('/synthesize', response_class=SynthesizeResponse)
async def synthesize(request: SynthesizeRequest) -> SynthesizeResponse:
	inputs = tokenizers[request.language.value](request.text, return_tensors='pt')
	model = models[request.language.value]
	
	with torch.no_grad():
		output = model(**inputs).waveform

	# 1. Convert the raw PyTorch tensor to a WAV byte stream in memory
	with io.BytesIO() as wav_buffer:
		scipy.io.wavfile.write(wav_buffer, rate=model.config.sampling_rate, data=output.float().numpy().T)
		wav_buffer.seek(0)
		
		# 2. Load the WAV audio using pydub
		audio = AudioSegment.from_wav(wav_buffer)

	# 3. Slow down the audio to 0.85x speed (makes it sound more natural)
	# Note: You can change 0.85 to 0.8 for slower, or 0.9 for faster.
	slowed_audio = audio._spawn(audio.raw_data, overrides={
		"frame_rate": int(audio.frame_rate * 0.85)
	}).set_frame_rate(audio.frame_rate)

	# 4. Export as MP3 to save bandwidth for village networks
	with io.BytesIO() as mp3_buffer:
		slowed_audio.export(mp3_buffer, format="mp3", bitrate="64k")
		mp3_buffer.seek(0)
		
		return SynthesizeResponse(content=mp3_buffer.getvalue())

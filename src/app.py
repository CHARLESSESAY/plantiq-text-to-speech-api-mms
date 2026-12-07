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
	media_type = 'audio/mpeg' 


app = fastapi.FastAPI()


@app.post('/synthesize', response_class=SynthesizeResponse)
async def synthesize(request: SynthesizeRequest) -> SynthesizeResponse:
	inputs = tokenizers[request.language.value](request.text, return_tensors='pt')
	model = models[request.language.value]
	
	with torch.no_grad():
		output = model(**inputs).waveform

	with io.BytesIO() as wav_buffer:
		scipy.io.wavfile.write(wav_buffer, rate=model.config.sampling_rate, data=output.float().numpy().T)
		wav_buffer.seek(0)
		
		audio = AudioSegment.from_wav(wav_buffer)

	# 1. Slow down the audio
	slowed_audio = audio._spawn(audio.raw_data, overrides={
		"frame_rate": int(audio.frame_rate * 0.85)
	}).set_frame_rate(audio.frame_rate)

	# 2. FIX: Add 200ms of silence to the end so it doesn't clip the final word
	silence = AudioSegment.silent(duration=200)
	final_audio = slowed_audio + silence

	# 3. Export as MP3
	with io.BytesIO() as mp3_buffer:
		final_audio.export(mp3_buffer, format="mp3", bitrate="64k")
		mp3_buffer.seek(0)
		
		return SynthesizeResponse(content=mp3_buffer.getvalue())

from frechet_audio_distance import FrechetAudioDistance

frechet = FrechetAudioDistance(
    model_name="vggish",
    sample_rate=16000,
    use_pca=False,
    use_activation=False,
    verbose=False
)
fad_score = frechet.score("/home/ec2-user/wavegan-master/ESC-50-master/animal_audio", "/home/ec2-user/wavegan-master/generated_audio_freeze")
print("FAD:", fad_score)

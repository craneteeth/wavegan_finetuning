import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

tf.reset_default_graph()
Dir = "train_lr10"
saver = tf.train.import_meta_graph(f'/home/ec2-user/wavegan-master/{Dir}/infer/infer.meta')
graph = tf.get_default_graph()
sess = tf.InteractiveSession()
saver.restore(sess, '/home/ec2-user/wavegan-master/train_esc/backup/model.ckpt-30783-copy')

ngenerate = 512
save_dir = "/home/ec2-user/wavegan-master/generated_audio"

import os
import re
import numpy as np
import PIL.Image
import time as time

os.makedirs(save_dir, exist_ok=True)

# find largest existing index
def get_start_index(directory):
    max_idx = -1
    pattern = re.compile(r"audio_(\d+)\.wav")
    for fname in os.listdir(directory):
        m = pattern.match(fname)
        if m:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    return max_idx + 1  # next index to start with

start_index = get_start_index(save_dir)

# sample latent vectors
_z = (np.random.rand(ngenerate, 100) * 2.) - 1.

# generate
z = graph.get_tensor_by_name('z:0')
G_z = graph.get_tensor_by_name('G_z:0')
start = time.time()
_G_z = sess.run(G_z, {z: _z})
print('Finished! (Took {} seconds)'.format(time.time() - start))

from scipy.io.wavfile import write

for i in range(ngenerate):
    idx = start_index + i
    wav_path = os.path.join(save_dir, f"audio_{idx}.wav")
    write(wav_path, 16000, _G_z[i])
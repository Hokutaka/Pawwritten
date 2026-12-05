# 昔の自作イラスト用 DCGAN を刷新。
# Keras 3 + PyTorch backend / 128×128 RGB 画像。
# 当時の実験をもとに、復習用として実装を再構成したもの。
# 問題ないと思いますが参考は確認してください。

# 参考論文
# https://arxiv.org/abs/1511.06434

# 当時の参考資料
# https://github.com/jacobgil/keras-dcgan
# https://qiita.com/nabechi6011/items/95eeb1d8aec2598efc65

import argparse
import math
import os
from pathlib import Path

# Keras を読み込む前にバックエンドを指定する。
os.environ.setdefault('KERAS_BACKEND', 'torch')

import keras
from keras.models import Sequential
from keras.layers import (Input, Dense, Reshape, BatchNormalization,
                          Activation, UpSampling2D, Conv2D, LeakyReLU,
                          Flatten, Dropout)
from keras.optimizers import Adam
import numpy as np
from PIL import Image, ImageOps

#-------------------------------------------------
# 固定値
#-------------------------------------------------

# Python ファイルの場所を基準とした固定ディレクトリ。
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / 'dataset'
GENERATED_IMAGE_DIR = BASE_DIR / 'generated_images'
WEIGHTS_DIR = BASE_DIR / 'weights'
G_WEIGHTS = WEIGHTS_DIR / 'generator.weights.h5'
D_WEIGHTS = WEIGHTS_DIR / 'discriminator.weights.h5'

# 当時のイラスト実験に合わせた学習条件。
IMAGE_SIZE = 128
LATENT_DIM = 100
BATCH_SIZE = 20
NUM_EPOCH = 500
GENERATE_COUNT = 1
PREVIEW_COUNT = 16


#-------------------------------------------------
# 画像の読み込みと保存
#-------------------------------------------------

# 画像の軸順序を (N, H, W, C) に統一する。
keras.config.set_image_data_format('channels_last')


def load_dataset():
    """自作イラストを (N, 128, 128, 3) の配列として読み込む。"""
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f'画像を {DATASET_DIR} に配置してください。')
    images = []
    extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    # ファイル名やクラスラベルは学習には使用しない。
    for path in sorted(DATASET_DIR.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        with Image.open(path) as source:
            # 画像の向きを補正し、透明部分を白背景に合成する。
            # 当時の実験メモの「背景を白に統一」という方針に合わせる。
            rgba = ImageOps.exif_transpose(source).convert('RGBA')
            white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white, rgba).convert('RGB')
            # アスペクト比を保って中央を正方形に切り出す。
            # 顔検出はしないので、顔を事前にトリミングしておくことを推奨。
            rgb = ImageOps.fit(rgb, (IMAGE_SIZE, IMAGE_SIZE),
                               method=Image.Resampling.LANCZOS)
            images.append(np.asarray(rgb, dtype=np.float32))
    if len(images) < 2:
        raise ValueError('dataset/ に画像を2枚以上用意してください。')
    # tanh の出力範囲に合わせて、画素値を 0〜255 から -1〜1 へ変換。
    return np.stack(images) / 127.5 - 1.0


def save_images(images, path):
    # RGB の生成画像をグリッドに並べて保存する。
    # 空きマスは白。tanh の出力を 0〜255 の uint8 に戻す。
    count, height, width, channels = images.shape
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    pixels = np.clip((images + 1.0) * 127.5, 0, 255).astype(np.uint8)
    grid = np.full((rows * height, cols * width, channels), 255, dtype=np.uint8)
    for i, pixel_image in enumerate(pixels):
        row, col = divmod(i, cols)
        grid[row*height:(row+1)*height, col*width:(col+1)*width] = pixel_image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)

#-------------------------------------------------
# モデル
#-------------------------------------------------

def generator_model():
    # 当時の Dense → Reshape → Upsampling → Conv の構造を維持する。
    # 100 次元の潜在変数から 8×8×128 の特徴マップを作る。
    model = Sequential(name='generator')
    model.add(Input(shape=(LATENT_DIM,)))
    model.add(Dense(1024))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dense(8 * 8 * 128))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Reshape((8, 8, 128)))
    # 解像度を段階的に拡大する。8 → 16 → 32 → 64。
    # 空間解像度を上げながら、特徴チャネル数を減らす。
    for filters in (128, 64, 32):
        model.add(UpSampling2D((2, 2)))
        model.add(Conv2D(filters, (5, 5), padding='same'))
        model.add(BatchNormalization())
        model.add(Activation('relu'))
    # 64×64×32 → 128×128×3。最後の3チャネルは RGB。
    model.add(UpSampling2D((2, 2)))
    model.add(Conv2D(3, (5, 5), padding='same'))
    model.add(Activation('tanh'))
    return model


def discriminator_model():
    model = Sequential(name='discriminator')
    model.add(Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)))
    # Pooling ではなくストライド付き畳み込みを使う。
    # 解像度は 128 → 64 → 32 → 16 → 8 と縮小する。
    for filters in (32, 64, 128, 128):
        model.add(Conv2D(filters, (5, 5), strides=2, padding='same'))
        model.add(LeakyReLU(negative_slope=0.2))
    # 空間的な特徴を平坦化して、全結合層で真偽を判定する。
    model.add(Flatten())
    model.add(Dense(256))
    model.add(LeakyReLU(negative_slope=0.2))
    model.add(Dropout(0.5))
    # 本物らしさを 0〜1 のスコアで出力する。
    model.add(Dense(1, activation='sigmoid'))
    return model


def sample_noise(count):
    # 一様分布から100次元の潜在変数を生成する。
    return np.random.uniform(-1, 1, (count, LATENT_DIM)).astype(np.float32)


#-------------------------------------------------
# 訓練と生成
#-------------------------------------------------

def train():
    dataset = load_dataset()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Training images: {len(dataset)}')
    generator = generator_model()
    discriminator = discriminator_model()
    # 当時の Adam の学習率・beta_1 を引き継ぐ。最適値とは限らない。
    discriminator.compile(optimizer=Adam(learning_rate=1e-5, beta_1=0.1),
                          loss='binary_crossentropy')
    discriminator.trainable = False
    # 結合モデルでは D を通して G に勾配を伝える。
    dcgan = Sequential([generator, discriminator], name='dcgan')
    dcgan.compile(optimizer=Adam(learning_rate=2e-4, beta_1=0.5),
                  loss='binary_crossentropy')
    # 毎エポック同じ潜在変数を使い、生成結果の変化を比較できるようにする。
    preview_noise = sample_noise(PREVIEW_COUNT)
    for epoch in range(1, NUM_EPOCH + 1):
        # 学習データの順番をエポックごとに変更する。
        order = np.random.permutation(len(dataset))
        for index, start in enumerate(range(0, len(dataset), BATCH_SIZE)):
            real = dataset[order[start:start+BATCH_SIZE]]
            # 最後のバッチが1枚なら1枚追加し、BatchNormalization に必要な枚数を確保。
            if len(real) == 1:
                real = np.concatenate([real, dataset[order[:1]]])
            count = len(real)
            # D の更新。本物を1、偽物を0として二値分類を学習する。
            fake = generator.predict(sample_noise(count), verbose=0)
            images = np.concatenate([real, fake])
            labels = np.concatenate([np.ones((count, 1)), np.zeros((count, 1))]).astype(np.float32)
            discriminator.trainable = True
            d_loss = discriminator.train_on_batch(images, labels)
            # G の更新。D の重みを固定し、偽物に対する目標ラベルを1にする。
            # D が本物と判定する方向に G のパラメータを更新する。
            discriminator.trainable = False
            g_loss = dcgan.train_on_batch(sample_noise(count), np.ones((count, 1), dtype=np.float32))
            print(f'epoch: {epoch}, batch: {index}, g_loss: {g_loss:.6f}, d_loss: {d_loss:.6f}')
        # Loss だけでは画質や新規性を判断できないため、生成画像も残す。
        save_images(generator.predict(preview_noise, verbose=0),
                    GENERATED_IMAGE_DIR / f'epoch_{epoch:04d}.png')
        # エポックごとに最新版の重みを保存。オプティマイザの状態は保存しない。
        generator.save_weights(G_WEIGHTS)
        discriminator.save_weights(D_WEIGHTS)


def generate(nice=False):
    # 学習済みの生成器を読み込み、画像を生成する。
    generator = generator_model()
    generator.load_weights(G_WEIGHTS)
    count = GENERATE_COUNT * 20 if nice else GENERATE_COUNT
    images = generator.predict(sample_noise(count), verbose=0)
    if nice:
        # 当時の --nice と同じ発想だが、画像形式に依存しない選別処理に変更。
        # D のスコアが高いことは、人間にとっての画質を保証しない。
        discriminator = discriminator_model()
        discriminator.load_weights(D_WEIGHTS)
        scores = discriminator.predict(images, verbose=0).reshape(-1)
        images = images[np.argsort(scores)[::-1][:GENERATE_COUNT]]
    save_images(images, GENERATED_IMAGE_DIR / 'generated_image.png')


#-------------------------------------------------
# コマンドライン引数の処理
#-------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('train', 'generate'), required=True)
    parser.add_argument('--nice', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    if args.mode == 'train':
        train()
    else:
        generate(nice=args.nice)
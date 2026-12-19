"""Replay saved test predictions against local images, checking the image hashes."""
import argparse
import json
import sys
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuroxai.core import ROOT, CLASSES, Predictor, resize_rgb
from sklearn.metrics import classification_report, confusion_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True, help='Directory containing Testing/class/image.jpg')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/phase2_best.keras')
    parser.add_argument('--limit', type=int, default=0, help='0 means all archived test images')
    args = parser.parse_args()
    frame = pd.read_csv(ROOT / 'research/test_predictions.csv')
    if args.limit:
        frame = frame.iloc[:args.limit]
    predictor = Predictor(args.model)
    actual, probabilities = [], []
    for start in range(0, len(frame), 16):
        chunk = frame.iloc[start:start+16]
        batch = []
        for row in chunk.itertuples():
            parts = Path(row.filepath).parts
            file = args.dataset.joinpath(*parts[parts.index('Testing'):])
            with Image.open(file) as im:
                im = im.convert('RGB')
                h = hashlib.sha256()
                h.update(str(im.size).encode())
                h.update(im.tobytes())
                if h.hexdigest() != row.sha256:
                    raise ValueError(f'Dataset content hash mismatch: {file}')
            # Match notebook tf.io.decode_image, including JPEG decoding defaults.
            import tensorflow as tf
            rgb = tf.io.decode_image(tf.io.read_file(str(file)), channels=3, expand_animations=False)
            batch.append(resize_rgb(rgb))
            actual.append(row.label)
        probabilities.extend(predictor.predict(np.asarray(batch)))
        print(f'{min(start+16,len(frame))}/{len(frame)}', flush=True)
    p = np.asarray(probabilities)
    predicted = np.asarray(CLASSES)[p.argmax(axis=1)]
    confidence = p.max(axis=1)
    result = {'checkpoint_sha256': predictor.digest, 'image_hashes_verified': True,
        'images': len(frame), 'full_replay': len(frame) == 1579,
        'accuracy': float(np.mean(predicted == actual)),
        'archived_class_agreement': float(np.mean(predicted == frame.predicted_class)),
        'max_confidence_difference': float(np.max(np.abs(confidence - frame.confidence))),
        'report': classification_report(actual, predicted, labels=list(CLASSES), output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(actual, predicted, labels=list(CLASSES)).tolist()}
    result['matches_archive'] = bool(result['full_replay'] and result['archived_class_agreement'] == 1 and result['max_confidence_difference'] < 1e-4)
    out = ROOT / 'research/checkpoint_verification.json'
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

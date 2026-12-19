# CELL 2
import os
from pathlib import Path

# Locate the attached Kaggle dataset
base_dir = Path("/kaggle/input/brain-tumor-mri-dataset")

# Verify available dataset paths
for root, dirs, files in os.walk("/kaggle/input"):
    if "Training" in dirs and "Testing" in dirs:
        base_dir = Path(root)
        break

train_dir = base_dir / "Training"
test_dir = base_dir / "Testing"

assert train_dir.is_dir(), "Training folder not found"
assert test_dir.is_dir(), "Testing folder not found"

print("Dataset path:", base_dir)
print("Training path:", train_dir)
print("Testing path:", test_dir)
print("Dataset connected successfully!")

# CELL 3
import pandas as pd

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

records = []

for split in ["Training", "Testing"]:
    for class_name in class_names:
        folder = base_dir / split / class_name

        assert folder.is_dir(), f"Missing folder: {folder}"

        count = sum(
            1 for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in valid_extensions
        )

        records.append({
            "Split": split,
            "Class": class_name,
            "Images": count
        })

df = pd.DataFrame(records)

distribution = df.pivot(
    index="Class",
    columns="Split",
    values="Images"
)

distribution["Total"] = distribution.sum(axis=1)

display(distribution)

print("Total training images:", distribution["Training"].sum())
print("Total testing images:", distribution["Testing"].sum())
print("Total dataset images:", distribution["Total"].sum())

# CELL 5
import hashlib
from collections import defaultdict
from PIL import Image
from tqdm.auto import tqdm

image_hashes = defaultdict(list)
corrupted_images = []

all_images = sorted([
    p for p in base_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in valid_extensions
])

for path in tqdm(all_images, desc="Checking images"):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")

            h = hashlib.sha256()
            h.update(str(img.size).encode())
            h.update(img.tobytes())

            image_hashes[h.hexdigest()].append(path)

    except Exception:
        corrupted_images.append(path)

duplicate_groups = [
    paths for paths in image_hashes.values()
    if len(paths) > 1
]

leakage_groups = [
    paths for paths in duplicate_groups
    if any("Training" in p.parts for p in paths)
    and any("Testing" in p.parts for p in paths)
]

print("\n--- Dataset Integrity Report ---")
print("Total images checked:", len(all_images))
print("Unique valid images:", len(image_hashes))
print("Corrupted images:", len(corrupted_images))
print("Duplicate image groups:", len(duplicate_groups))
print("Train-test leakage groups:", len(leakage_groups))


# CELL 6
from pathlib import Path
import pandas as pd

clean_records = []
conflicting_groups = 0

for image_hash, paths in image_hashes.items():

    # Check whether identical images have different labels
    labels = {p.parent.name for p in paths}

    if len(labels) > 1:
        conflicting_groups += 1
        continue

    # Preserve testing images over training duplicates
    test_paths = [
        p for p in paths if "Testing" in p.parts
    ]

    if test_paths:
        selected = sorted(test_paths)[0]
        split = "Testing"
    else:
        selected = sorted(paths)[0]
        split = "Training"

    clean_records.append({
        "filepath": str(selected),
        "label": selected.parent.name,
        "split": split,
        "sha256": image_hash
    })

clean_df = pd.DataFrame(clean_records)

# Verify that every retained image is unique
assert clean_df["sha256"].is_unique

# Save the cleaned dataset manifest
clean_df.to_csv(
    "/kaggle/working/clean_dataset.csv",
    index=False
)

print("--- Clean Dataset Report ---")

display(pd.crosstab(
    clean_df["label"],
    clean_df["split"],
    margins=True
))

print("Original images:", len(all_images))
print("Retained images:", len(clean_df))
print("Excluded images:", len(all_images) - len(clean_df))
print("Conflicting label groups:", conflicting_groups)
print("Remaining exact train-test leakage: 0")

print("\nClean dataset manifest saved successfully!")

# CELL 7
from sklearn.model_selection import train_test_split

SEED = 42

# Separate training pool and testing data
train_pool = clean_df[
    clean_df["split"] == "Training"
].copy()

test_df = clean_df[
    clean_df["split"] == "Testing"
].copy()

# Create stratified training and validation sets
train_df, val_df = train_test_split(
    train_pool,
    test_size=0.15,
    random_state=SEED,
    stratify=train_pool["label"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Assign split names
train_df["split"] = "Training"
val_df["split"] = "Validation"
test_df["split"] = "Testing"

# Combine all splits
final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Verify no exact duplicate leakage
assert final_df["sha256"].is_unique
assert len(final_df) == len(clean_df)

# Save final dataset splits
final_df.to_csv(
    "/kaggle/working/final_dataset_splits.csv",
    index=False
)

print("--- Final Dataset Distribution ---")

display(pd.crosstab(
    final_df["label"],
    final_df["split"],
    margins=True
))

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("Total images:", len(final_df))

print("\nDataset splitting completed successfully!")

# CELL 9
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications.resnet50 import (
    ResNet50,
    preprocess_input
)

from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# Detect available GPUs
gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("GPU not detected!")

# Configure GPU memory management
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Set random seed for reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Number of GPUs:", len(gpus))
print("Available GPUs:", gpus)
print("Random seed:", SEED)

print("\nEnvironment configured successfully!")

# CELL 12
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

class_to_idx = {
    name: i for i, name in enumerate(class_names)
}

# Training-only data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal", seed=42),
    tf.keras.layers.RandomRotation(15/360, seed=43),
    tf.keras.layers.RandomZoom(0.1, seed=44)
])

# Read and resize individual images
def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)

    label = tf.one_hot(label, depth=4)

    return image, label


def prepare_dataset(dataframe, training=False):

    paths = dataframe["filepath"].tolist()

    labels = dataframe["label"].map(
        class_to_idx
    ).tolist()

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    if training:
        dataset = dataset.map(
            lambda x, y: (
                augmentation(x, training=True), y
            ),
            num_parallel_calls=1
        )

    # ResNet50-specific preprocessing
    dataset = dataset.map(
        lambda x, y: (preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


train_ds = prepare_dataset(train_df, training=True)
val_ds = prepare_dataset(val_df)
test_ds = prepare_dataset(test_df)

# Verify one validation batch
for images, labels in val_ds.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

print("\nClass mapping:", class_to_idx)
print("Training batches:", len(train_ds))
print("Validation batches:", len(val_ds))
print("Testing batches:", len(test_ds))

print("\nData pipeline prepared successfully!")

# CELL 13
from pathlib import Path

SAVE_DIR = "/kaggle/working/btp_results"

checkpoint = Path(SAVE_DIR) / "phase1_best.keras"

assert checkpoint.exists(), "Checkpoint not found!"

# Load previously trained model
model = tf.keras.models.load_model(checkpoint)

print("Phase 1 model loaded successfully!")
print("Total parameters:", model.count_params())

# Verify recovered model performance
val_loss, val_acc = model.evaluate(val_ds, verbose=1)

print(f"Validation Accuracy: {val_acc * 100:.4f}%")
print(f"Validation Loss: {val_loss:.6f}")

# CELL 14
from tensorflow.keras.callbacks import CSVLogger
import shutil

# Unfreeze final convolutional stage
for layer in model.layers:
    layer.trainable = (
        layer.name.startswith("conv5_")
        and not isinstance(layer, BatchNormalization)
    ) or isinstance(layer, Dense)

# Recompile for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_phase2 = [
    ModelCheckpoint(
        filepath=f"{SAVE_DIR}/phase2_best.keras",
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    CSVLogger(f"{SAVE_DIR}/phase2_history.csv")
]

print("Trainable parameters:",
      sum(np.prod(w.shape) for w in model.trainable_weights))

# Resume fine-tuning
history_phase2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks_phase2,
    verbose=1
)

# Automatically create backup
shutil.make_archive(
    "/kaggle/working/BTP_Model_Backup",
    "zip",
    SAVE_DIR
)

print("\nPhase 2 training completed!")
print("Model backup ZIP created successfully!")

# CELL 15
results = []

# Compare both saved checkpoints
for phase in ["phase1", "phase2"]:

    candidate = tf.keras.models.load_model(
        f"{SAVE_DIR}/{phase}_best.keras"
    )

    val_loss, val_acc = candidate.evaluate(
        val_ds, verbose=0
    )

    results.append({
        "Phase": phase,
        "Validation Loss": val_loss,
        "Validation Accuracy (%)": val_acc * 100
    })

    del candidate

comparison_df = pd.DataFrame(results)

display(comparison_df)

# Select the model with lowest validation loss
best_phase = comparison_df.loc[
    comparison_df["Validation Loss"].idxmin(),
    "Phase"
]

model = tf.keras.models.load_model(
    f"{SAVE_DIR}/{best_phase}_best.keras"
)

model.save(f"{SAVE_DIR}/final_resnet50.keras")

comparison_df.to_csv(
    f"{SAVE_DIR}/model_comparison.csv",
    index=False
)

print("Selected model:", best_phase)
print("Final model ready for evaluation!")

# CELL 16
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Generate predictions
y_prob = model.predict(test_ds, verbose=1)

y_pred = np.argmax(y_prob, axis=1)

y_true = test_df["label"].map(class_to_idx).to_numpy()

assert len(y_true) == len(y_pred)

# Calculate accuracy
test_acc = accuracy_score(y_true, y_pred)

print("\n--- FINAL TEST RESULTS ---")
print(f"Test Accuracy: {test_acc * 100:.4f}%")
print("Total test images:", len(y_true))
print("Correct predictions:", np.sum(y_true == y_pred))
print("Incorrect predictions:", np.sum(y_true != y_pred))

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

display(report_df)

report_df.to_csv(
    f"{SAVE_DIR}/classification_report.csv"
)

# Confusion matrix
cm = confusion_matrix(
    y_true, y_pred,
    labels=range(len(class_names))
)

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
).plot(ax=ax, cmap="Blues")

plt.title("ResNet50 - Final Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    f"{SAVE_DIR}/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save individual predictions
predictions_df = test_df.copy()

predictions_df["predicted_class"] = [
    class_names[i] for i in y_pred
]

predictions_df["confidence"] = np.max(y_prob, axis=1)
predictions_df["correct"] = y_true == y_pred

predictions_df.to_csv(
    f"{SAVE_DIR}/test_predictions.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

# CELL 17
# Grad-CAM implementation

LAST_CONV_LAYER = "conv5_block3_out"

# Create a model that exposes feature maps
grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(LAST_CONV_LAYER).output,
        model.layers[-2].output,
        model.output
    ]
)

classifier = model.layers[-1]


def make_gradcam_heatmap(rgb_image, class_index=None):

    image = tf.cast(rgb_image, tf.float32)
    image = tf.expand_dims(image, axis=0)

    image = preprocess_input(image)

    with tf.GradientTape() as tape:

        tape.watch(image)

        feature_maps, features, probabilities = grad_model(
            image, training=False
        )

        # Calculate class scores before softmax
        logits = (
            tf.matmul(features, classifier.kernel)
            + classifier.bias
        )

        if class_index is None:
            class_index = int(
                tf.argmax(probabilities[0]).numpy()
            )

        class_score = logits[:, class_index]

    # Calculate gradients
    grads = tape.gradient(
        class_score, feature_maps
    )

    # Calculate importance of each channel
    weights = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    # Weighted combination of feature maps
    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    # Keep positive contributions
    heatmap = tf.nn.relu(heatmap)

    # Normalize safely between 0 and 1
    heatmap = tf.math.divide_no_nan(
        heatmap, tf.reduce_max(heatmap)
    )

    return heatmap.numpy(), class_index


print("Grad-CAM configured successfully!")
print("Target layer:", LAST_CONV_LAYER)
print("Feature map shape:",
      model.get_layer(LAST_CONV_LAYER).output.shape)

# CELL 18
# Select representative correct and incorrect predictions

samples = []

for class_name in class_names:
    for correct in [True, False]:

        subset = predictions_df[
            (predictions_df["label"] == class_name) &
            (predictions_df["correct"] == correct)
        ]

        if not subset.empty:
            samples.append(
                subset.sample(1, random_state=SEED).iloc[0]
            )

gradcam_samples = pd.DataFrame(samples)

fig, axes = plt.subplots(
    len(samples), 3,
    figsize=(12, 3 * len(samples)),
    squeeze=False
)

for i, row in enumerate(samples):

    # Load image using the same evaluation pipeline
    image, _ = load_image(
        tf.constant(row["filepath"]),
        tf.constant(class_to_idx[row["label"]])
    )

    rgb_image = image.numpy()

    # Generate Grad-CAM for predicted class
    heatmap, pred_idx = make_gradcam_heatmap(rgb_image)

    assert np.isfinite(heatmap).all()
    assert class_names[pred_idx] == row["predicted_class"]

    # Resize heatmap to image dimensions
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        IMG_SIZE
    ).numpy().squeeze()

    original = np.clip(rgb_image / 255.0, 0, 1)

    status = "Correct" if row["correct"] else "Incorrect"

    # Original MRI
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(
        f"Actual: {row['label']}"
    )

    # Grad-CAM heatmap
    axes[i, 1].imshow(
        heatmap_resized,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[i, 1].set_title("Grad-CAM Heatmap")

    # Overlay
    axes[i, 2].imshow(original)
    axes[i, 2].imshow(
        heatmap_resized,
        cmap="jet",
        alpha=0.4,
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title(
        f"Predicted: {class_names[pred_idx]}\n"
        f"Confidence: {row['confidence']:.2%} | {status}",
        color="green" if row["correct"] else "red"
    )

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

plt.savefig(
    f"{SAVE_DIR}/gradcam_analysis.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

gradcam_samples.to_csv(
    f"{SAVE_DIR}/gradcam_samples.csv",
    index=False
)

print("Grad-CAM visualizations saved successfully!")

# CELL 19
from tqdm.auto import tqdm
from sklearn.metrics import auc

# Experimental configuration
GRID = 7
N_REGIONS = GRID * GRID
N_RANDOM = 3

steps = np.rint(
    np.linspace(0, N_REGIONS, 15)
).astype(int)

fractions = steps / N_REGIONS

rng = np.random.default_rng(SEED)

# Select 25 test images from each class
faithfulness_samples = pd.concat([
    test_df[test_df["label"] == name].sample(
        25, random_state=SEED
    )
    for name in class_names
], ignore_index=True)

faithfulness_samples.to_csv(
    f"{SAVE_DIR}/faithfulness_samples.csv",
    index=False
)

# Create 49 equal-sized image regions
region_ids = np.arange(N_REGIONS).reshape(GRID, GRID)

region_ids = np.repeat(
    np.repeat(region_ids, 32, axis=0),
    32, axis=1
)


def faithfulness_curves(image, order, target):

    deletion_images = []
    insertion_images = []

    for k in steps:

        mask = np.isin(
            region_ids, order[:k]
        )[..., None]

        deletion_images.append(
            np.where(mask, 0.0, image)
        )

        insertion_images.append(
            np.where(mask, image, 0.0)
        )

    batch = np.asarray(
        deletion_images + insertion_images,
        dtype=np.float32
    )

    batch = preprocess_input(batch)

    scores = model(
        batch, training=False
    ).numpy()[:, target]

    n = len(steps)

    return scores[:n], scores[n:]


results = []
all_curves = {
    "Grad-CAM": [],
    "Random": []
}

for _, row in tqdm(
    faithfulness_samples.iterrows(),
    total=len(faithfulness_samples),
    desc="Faithfulness evaluation"
):

    image, _ = load_image(
        tf.constant(row["filepath"]),
        tf.constant(class_to_idx[row["label"]])
    )

    image = image.numpy()

    heatmap, target = make_gradcam_heatmap(image)

    assert np.isfinite(heatmap).all()

    # Rank regions by Grad-CAM importance.
    # Randomize ties to avoid spatial ordering bias.
    perm = rng.permutation(N_REGIONS)

    order = perm[np.argsort(
        -heatmap.flatten()[perm],
        kind="stable"
    )]

    gd, gi = faithfulness_curves(
        image, order, target
    )

    random_d = []
    random_i = []

    for _ in range(N_RANDOM):

        random_order = rng.permutation(N_REGIONS)

        rd, ri = faithfulness_curves(
            image, random_order, target
        )

        random_d.append(rd)
        random_i.append(ri)

    rd = np.mean(random_d, axis=0)
    ri = np.mean(random_i, axis=0)

    for method, d, i in [
        ("Grad-CAM", gd, gi),
        ("Random", rd, ri)
    ]:

        results.append({
            "filepath": row["filepath"],
            "actual_class": row["label"],
            "predicted_class": class_names[target],
            "method": method,
            "deletion_auc": auc(fractions, d),
            "insertion_auc": auc(fractions, i),
            "zero_heatmap": bool(np.max(heatmap) == 0)
        })

        all_curves[method].append([d, i])


# Save numerical results
faithfulness_df = pd.DataFrame(results)

faithfulness_df.to_csv(
    f"{SAVE_DIR}/gradcam_faithfulness.csv",
    index=False
)

summary = faithfulness_df.groupby("method")[
    ["deletion_auc", "insertion_auc"]
].agg(["mean", "std"])

print("--- FAITHFULNESS RESULTS ---")
display(summary)

# Plot average deletion and insertion curves
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for method, curves in all_curves.items():

    mean_curves = np.mean(curves, axis=0)

    axes[0].plot(
        fractions, mean_curves[0],
        marker="o", label=method
    )

    axes[1].plot(
        fractions, mean_curves[1],
        marker="o", label=method
    )

for ax, title in zip(
    axes, ["Deletion Test", "Insertion Test"]
):
    ax.set_title(title)
    ax.set_xlabel("Fraction of image regions")
    ax.set_ylabel("Predicted class probability")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{SAVE_DIR}/faithfulness_gradcam.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Images evaluated:", len(faithfulness_samples))
print("Faithfulness evaluation completed!")

# CELL 20
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

# Compare methods on the same images
paired = faithfulness_df.pivot(
    index=["filepath", "actual_class"],
    columns="method",
    values=["deletion_auc", "insertion_auc"]
)

# Positive differences favour Grad-CAM
deletion_gain = (
    paired["deletion_auc"]["Random"]
    - paired["deletion_auc"]["Grad-CAM"]
).to_numpy()

insertion_gain = (
    paired["insertion_auc"]["Grad-CAM"]
    - paired["insertion_auc"]["Random"]
).to_numpy()

# Paired bootstrap confidence intervals
rng_stats = np.random.default_rng(42)

stats_results = []

for metric, values in [
    ("Deletion improvement", deletion_gain),
    ("Insertion improvement", insertion_gain)
]:

    indices = rng_stats.integers(
        0, len(values),
        size=(10000, len(values))
    )

    bootstrap_means = values[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    stats_results.append({
        "Metric": metric,
        "Mean improvement": values.mean(),
        "CI lower (95%)": lower,
        "CI upper (95%)": upper,
        "Images improved (%)": (values > 0).mean() * 100
    })

stats_df = pd.DataFrame(stats_results)

display(stats_df)

stats_df.to_csv(
    f"{SAVE_DIR}/faithfulness_statistics.csv",
    index=False
)

print("Zero heatmaps:",
      faithfulness_df[
          faithfulness_df["method"] == "Grad-CAM"
      ]["zero_heatmap"].sum())

# Save individual experimental curves
np.savez_compressed(
    f"{SAVE_DIR}/faithfulness_curves.npz",
    fractions=fractions,
    gradcam=np.asarray(all_curves["Grad-CAM"]),
    random=np.asarray(all_curves["Random"])
)

# Backup experimental results
backup_path = "/kaggle/working/BTP_XAI_Results.zip"

with ZipFile(backup_path, "w", ZIP_DEFLATED) as z:

    for file in Path(SAVE_DIR).rglob("*"):

        if file.suffix in {".csv", ".png", ".npz"}:
            z.write(file, file.name)

    z.write(
        "/kaggle/working/final_dataset_splits.csv",
        "final_dataset_splits.csv"
    )

print("\nResearch results backed up successfully!")
print("Backup:", backup_path)

# CELL 21
import sys
import subprocess
from importlib.metadata import version

# Install LIME if unavailable
try:
    import lime
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "lime"
    ])

from lime import lime_image

# Prediction function for LIME
def lime_predict(images):

    images = np.asarray(
        images, dtype=np.float32
    )

    images = preprocess_input(images.copy())

    return model(
        images, training=False
    ).numpy()


# Use the same 7x7 regions as Grad-CAM
def grid_segmentation(image):
    return region_ids.copy()


def make_lime_heatmap(rgb_image, target=None):

    if target is None:
        probabilities = lime_predict(
            rgb_image[np.newaxis, ...]
        )
        target = int(np.argmax(probabilities[0]))

    explainer = lime_image.LimeImageExplainer(
        random_state=SEED,
        feature_selection="none"
    )

    explanation = explainer.explain_instance(
        image=rgb_image.astype(np.float32),
        classifier_fn=lime_predict,
        labels=(target,),
        top_labels=None,
        hide_color=0,
        num_features=49,
        num_samples=1000,
        batch_size=32,
        segmentation_fn=grid_segmentation,
        random_seed=SEED
    )

    weights = np.zeros(49)

    for region, weight in explanation.local_exp[target]:
        weights[region] = weight

    return weights.reshape(7, 7), target, explanation.score


print("LIME version:", version("lime"))
print("Explanation regions: 49")
print("Perturbation samples per image: 1000")
print("LIME configured successfully!")

# CELL 22
# Test LIME on one image

sample = faithfulness_samples.iloc[0]

image, _ = load_image(
    tf.constant(sample["filepath"]),
    tf.constant(class_to_idx[sample["label"]])
)

rgb_image = image.numpy()

# Generate LIME explanation
lime_map, target, lime_score = make_lime_heatmap(
    rgb_image
)

assert lime_map.shape == (7, 7)
assert np.isfinite(lime_map).all()

# Generate Grad-CAM for the same image and class
gradcam_map, _ = make_gradcam_heatmap(
    rgb_image, class_index=target
)

# Resize explanation maps
lime_resized = np.repeat(
    np.repeat(lime_map, 32, axis=0),
    32, axis=1
)

gradcam_resized = tf.image.resize(
    gradcam_map[..., None],
    IMG_SIZE
).numpy().squeeze()

original = np.clip(rgb_image / 255.0, 0, 1)

# Display results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(original)
axes[0].set_title(f"Actual: {sample['label']}")

axes[1].imshow(original)
axes[1].imshow(
    gradcam_resized,
    cmap="jet",
    alpha=0.4,
    vmin=0,
    vmax=1
)
axes[1].set_title("Grad-CAM")

limit = max(np.max(np.abs(lime_map)), 1e-8)

axes[2].imshow(original)

im = axes[2].imshow(
    lime_resized,
    cmap="RdBu_r",
    alpha=0.5,
    vmin=-limit,
    vmax=limit
)

axes[2].set_title("LIME")
fig.colorbar(im, ax=axes[2], fraction=0.046)

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"Predicted class: {class_names[target]}"
)

plt.tight_layout()

plt.savefig(
    f"{SAVE_DIR}/lime_pilot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Actual class:", sample["label"])
print("Predicted class:", class_names[target])
print("LIME local R2 score:", lime_score)
print("Positive regions:", np.sum(lime_map > 0))
print("Negative regions:", np.sum(lime_map < 0))
print("LIME pilot completed successfully!")

# CELL 23
for v in ["model", "class_names", "sample",
          "lime_map", "make_gradcam_heatmap"]:
    print(v, ":", "Available" if v in globals() else "Missing")

# CELL 24
import os

for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith((".keras", ".csv", ".zip", ".h5")):
            print(os.path.join(root, f))

# CELL 25
from pathlib import Path
import zipfile
import tensorflow as tf
import pandas as pd

paths = list(Path("/kaggle/input").rglob("phase2_best.keras"))

assert len(paths) == 1, f"Checkpoints found: {paths}"

path = paths[0]

print("Path:", path)
print("File size (MB):", path.stat().st_size / 1024**2)
print("Valid archive:", zipfile.is_zipfile(path))

model = tf.keras.models.load_model(str(path), compile=False)

df = pd.read_csv(path.parent / "final_dataset_splits.csv")

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Dataset shape:", df.shape)

display(df.head())

# CELL 26
import os

print("Dataset distribution:")
display(pd.crosstab(df["label"], df["split"], margins=True))

print("Duplicate hashes:", df["sha256"].duplicated().sum())

print("Missing image files:",
      (~df["filepath"].map(os.path.isfile)).sum())

print("Class labels:", sorted(df["label"].unique()))

# CELL 27
from pathlib import Path
import zipfile

for p in Path("/kaggle/input").rglob("*"):
    if p.is_file() and p.suffix in [".csv", ".zip"]:
        print(p)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                print(*z.namelist(), sep="\n")

# CELL 28
from pathlib import Path
import pandas as pd

RESULTS = next(
    Path("/kaggle/input").rglob("faithfulness_samples.csv")
).parent

faith_samples = pd.read_csv(
    RESULTS / "faithfulness_samples.csv"
)

gradcam_results = pd.read_csv(
    RESULTS / "gradcam_faithfulness.csv"
)

predictions = pd.read_csv(
    RESULTS / "test_predictions.csv"
)

print("Faithfulness samples:", faith_samples.shape)
print("Grad-CAM results:", gradcam_results.shape)
print("Test predictions:", predictions.shape)

print("\nSample columns:", faith_samples.columns.tolist())
display(faith_samples.head())

print("\nGrad-CAM columns:", gradcam_results.columns.tolist())
display(gradcam_results.head())

# CELL 29
print("Samples per class:")
display(faith_samples["label"].value_counts())

print("Results per method:")
display(gradcam_results["method"].value_counts())

print("Unique test images:",
      gradcam_results["filepath"].nunique())

print("Duplicate image-method pairs:",
      gradcam_results.duplicated(["filepath", "method"]).sum())

print("Same sample set:",
      set(faith_samples["filepath"]) ==
      set(gradcam_results["filepath"]))

print("Mean faithfulness scores:")
display(gradcam_results.groupby("method")[
    ["deletion_auc", "insertion_auc"]
].mean())

print("Zero heatmaps:")
display(gradcam_results.groupby("method")["zero_heatmap"].sum())

# CELL 30
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import auc
from tensorflow.keras.applications.resnet50 import preprocess_input
from pathlib import Path

SEED = 42
IMG_SIZE = (224, 224)
GRID = 7
N_REGIONS = 49
N_RANDOM = 3

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

class_to_idx = {
    name: i for i, name in enumerate(class_names)
}

SAVE_DIR = "/kaggle/working/btp_results"
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

steps = np.rint(
    np.linspace(0, N_REGIONS, 15)
).astype(int)

fractions = steps / N_REGIONS

region_ids = np.arange(49).reshape(7, 7)

region_ids = np.repeat(
    np.repeat(region_ids, 32, axis=0),
    32, axis=1
)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)

    return image, tf.one_hot(label, depth=4)


def faithfulness_curves(image, order, target):
    deletion_images = []
    insertion_images = []

    for k in steps:
        mask = np.isin(
            region_ids, order[:k]
        )[..., None]

        deletion_images.append(
            np.where(mask, 0.0, image)
        )

        insertion_images.append(
            np.where(mask, image, 0.0)
        )

    batch = np.asarray(
        deletion_images + insertion_images,
        dtype=np.float32
    )

    batch = preprocess_input(batch)

    scores = model(
        batch, training=False
    ).numpy()[:, target]

    n = len(steps)

    return scores[:n], scores[n:]


faithfulness_samples = faith_samples.copy()

sample = faithfulness_samples.iloc[0]

image, _ = load_image(
    tf.constant(sample["filepath"]),
    tf.constant(class_to_idx[sample["label"]])
)

rgb_image = image.numpy()

prob = model(
    preprocess_input(rgb_image[None].copy()),
    training=False
).numpy()[0]

target = int(np.argmax(prob))

saved = predictions.loc[
    predictions["filepath"] == sample["filepath"]
].iloc[0]

print("Actual class:", sample["label"])
print("Restored model prediction:", class_names[target])
print("Saved prediction:", saved["predicted_class"])
print("Current confidence:", prob[target])
print("Saved confidence:", saved["confidence"])

print("Prediction matches:",
      class_names[target] == saved["predicted_class"])

print("Region grid:", region_ids.shape)
print("Number of regions:", N_REGIONS)
print("Evaluation points:", len(steps))
print("GPU:", tf.config.list_physical_devices("GPU"))

print("Evaluation functions restored!")

# CELL 31
import sys
import subprocess

try:
    import lime
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "lime"
    ])

from lime import lime_image

def lime_predict(images):
    images = np.asarray(images, dtype=np.float32)
    images = preprocess_input(images.copy())
    return model(images, training=False).numpy()


def grid_segmentation(image):
    return region_ids.copy()


def make_lime_heatmap(rgb_image, target=None):

    if target is None:
        target = int(np.argmax(
            lime_predict(rgb_image[None])[0]
        ))

    explainer = lime_image.LimeImageExplainer(
        random_state=SEED,
        feature_selection="none"
    )

    explanation = explainer.explain_instance(
        image=rgb_image.astype(np.float32),
        classifier_fn=lime_predict,
        labels=(target,),
        top_labels=None,
        hide_color=0,
        num_features=49,
        num_samples=1000,
        batch_size=32,
        segmentation_fn=grid_segmentation,
        random_seed=SEED
    )

    weights = np.zeros(49)

    for region, weight in explanation.local_exp[target]:
        weights[region] = weight

    return weights.reshape(7, 7), target, explanation.score


lime_map, target, lime_score = make_lime_heatmap(
    rgb_image
)

assert lime_map.shape == (7, 7)
assert np.isfinite(lime_map).all()

rng_lime = np.random.default_rng(SEED)
perm = rng_lime.permutation(N_REGIONS)

order = perm[np.argsort(
    -lime_map.flatten()[perm],
    kind="stable"
)]

ld, li = faithfulness_curves(
    rgb_image, order, target
)

print("Predicted class:", class_names[target])
print("LIME local R2:", lime_score)
print("Positive regions:", np.sum(lime_map > 0))
print("Negative regions:", np.sum(lime_map < 0))
print("LIME deletion AUC:", auc(fractions, ld))
print("LIME insertion AUC:", auc(fractions, li))

print("\nPrevious results for the same image:")
display(gradcam_results[
    gradcam_results["filepath"] == sample["filepath"]
][["method", "deletion_auc", "insertion_auc"]])

print("LIME faithfulness pilot completed!")

# CELL 32
from tqdm.auto import tqdm

lime_results = []
lime_curves = []
lime_weights = []

rng = np.random.default_rng(SEED)

saved_predictions = predictions.set_index("filepath")

for _, row in tqdm(
    faith_samples.iterrows(),
    total=len(faith_samples),
    desc="LIME evaluation"
):

    img, _ = load_image(
        tf.constant(row["filepath"]),
        tf.constant(class_to_idx[row["label"]])
    )

    img = img.numpy()

    prob = lime_predict(img[None])[0]
    target = int(np.argmax(prob))

    saved = saved_predictions.loc[row["filepath"]]

    assert class_names[target] == saved["predicted_class"]

    assert np.isclose(
        prob[target],
        saved["confidence"],
        atol=1e-4
    )

    heatmap, target, score = make_lime_heatmap(
        img, target
    )

    assert np.isfinite(heatmap).all()

    perm = rng.permutation(N_REGIONS)

    order = perm[np.argsort(
        -heatmap.flatten()[perm],
        kind="stable"
    )]

    # Preserve original Grad-CAM random sequence
    for _ in range(N_RANDOM):
        rng.permutation(N_REGIONS)

    d, i = faithfulness_curves(
        img, order, target
    )

    lime_results.append({
        "filepath": row["filepath"],
        "actual_class": row["label"],
        "predicted_class": class_names[target],
        "method": "LIME",
        "deletion_auc": auc(fractions, d),
        "insertion_auc": auc(fractions, i),
        "local_r2": score,
        "positive_regions": int(np.sum(heatmap > 0)),
        "negative_regions": int(np.sum(heatmap < 0)),
        "zero_heatmap": bool(np.all(heatmap == 0))
    })

    lime_curves.append([d, i])
    lime_weights.append(heatmap)

    # Save progress after every image
    pd.DataFrame(lime_results).to_csv(
        f"{SAVE_DIR}/lime_faithfulness.csv",
        index=False
    )

    np.savez_compressed(
        f"{SAVE_DIR}/lime_curves.npz",
        fractions=fractions,
        lime=np.asarray(lime_curves),
        weights=np.asarray(lime_weights)
    )

lime_df = pd.DataFrame(lime_results)

print("\n--- LIME FAITHFULNESS RESULTS ---")

display(lime_df[
    ["deletion_auc", "insertion_auc", "local_r2"]
].describe())

print("Images evaluated:", len(lime_df))
print("Zero heatmaps:", lime_df["zero_heatmap"].sum())
print("Results saved successfully!")

# CELL 33
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
import os

save_dir = Path(SAVE_DIR)

lime_file = save_dir / "lime_faithfulness.csv"
curves_file = save_dir / "lime_curves.npz"

check = pd.read_csv(lime_file)

assert len(check) == 100
assert check["filepath"].is_unique
assert check["filepath"].tolist() == faith_samples["filepath"].tolist()

with np.load(curves_file) as data:
    assert data["lime"].shape == (100, 2, 15)
    assert data["weights"].shape == (100, 7, 7)

backup = Path("/kaggle/working/BTP_XAI_Results_v2.zip")

files = {
    str(p.relative_to(RESULTS)): p
    for p in RESULTS.rglob("*")
    if p.is_file()
}

files["lime_faithfulness.csv"] = lime_file
files["lime_curves.npz"] = curves_file

with ZipFile(backup, "w", ZIP_DEFLATED) as z:
    for name, file in sorted(files.items()):
        z.write(file, name)

with ZipFile(backup) as z:
    assert z.testzip() is None
    print("Backup files:")
    print(*z.namelist(), sep="\n")

print("\nLIME results verified:", len(check))
print("Backup size (MB):", backup.stat().st_size / 1024**2)
print("Backup verified successfully!")

display(FileLink(os.path.relpath(backup)))

# CELL 34
import shap
import numpy as np

# Verify the attached backup
v2 = next(
    p.parent for p in Path("/kaggle/input").rglob("lime_faithfulness.csv")
    if "btp-xai-results-v2" in str(p)
)

assert len(pd.read_csv(v2 / "lime_faithfulness.csv")) == 100

with np.load(v2 / "lime_curves.npz") as data:
    assert data["weights"].shape == (100, 7, 7)
    assert data["lime"].shape == (100, 2, 15)

print("Permanent backup verified!")
print("SHAP version:", shap.__version__)


def make_shap_heatmap(rgb_image, target):

    def predict_masks(masks):
        scores = []

        for start in range(0, len(masks), 32):
            m = masks[start:start + 32]

            visible = m[:, region_ids].astype(bool)

            images = np.where(
                visible[..., None],
                rgb_image[None],
                0.0
            ).astype(np.float32)

            scores.extend(lime_predict(images)[:, target])

        return np.asarray(scores)

    explainer = shap.PermutationExplainer(
        predict_masks,
        np.zeros((1, 49)),
        seed=SEED
    )

    explanation = explainer(
        np.ones((1, 49)),
        max_evals=990,
        batch_size=32
    )

    weights = explanation.values[0]
    base = float(explanation.base_values.reshape(-1)[0])

    return weights.reshape(7, 7), base


target = int(np.argmax(lime_predict(rgb_image[None])[0]))

shap_map, base_value = make_shap_heatmap(
    rgb_image, target
)

confidence = lime_predict(rgb_image[None])[0, target]

print("Predicted class:", class_names[target])
print("Base value:", base_value)
print("SHAP values sum:", shap_map.sum())
print("Model confidence:", confidence)

print("Reconstructed confidence:",
      base_value + shap_map.sum())

print("Additivity error:",
      abs(confidence - base_value - shap_map.sum()))

print("Positive regions:", np.sum(shap_map > 0))
print("Negative regions:", np.sum(shap_map < 0))

assert np.isfinite(shap_map).all()

plt.figure(figsize=(6, 5))
plt.imshow(rgb_image.astype("uint8"))
plt.imshow(
    np.repeat(np.repeat(shap_map, 32, axis=0), 32, axis=1),
    cmap="coolwarm",
    alpha=0.5,
    vmin=-np.abs(shap_map).max(),
    vmax=np.abs(shap_map).max()
)
plt.colorbar(label="SHAP contribution")
plt.title("SHAP - " + class_names[target])
plt.axis("off")
plt.savefig(f"{SAVE_DIR}/shap_pilot.png", dpi=300)
plt.show()

# CELL 35
black_image = np.zeros_like(rgb_image)

black_probs = lime_predict(black_image[None])[0]
original_probs = lime_predict(rgb_image[None])[0]

print("Prediction probabilities:")

display(pd.DataFrame({
    "Class": class_names,
    "Black image": black_probs,
    "Original image": original_probs
}))

# Rank regions by SHAP contribution
rng = np.random.default_rng(SEED)
perm = rng.permutation(N_REGIONS)

order = perm[np.argsort(
    -shap_map.flatten()[perm],
    kind="stable"
)]

# Evaluate faithfulness
sd, si = faithfulness_curves(
    rgb_image, order, target
)

print("SHAP deletion AUC:", auc(fractions, sd))
print("SHAP insertion AUC:", auc(fractions, si))

print("\nDeletion start:", sd[0])
print("Deletion end:", sd[-1])
print("Insertion start:", si[0])
print("Insertion end:", si[-1])

# CELL 36
from tqdm.auto import tqdm
from pathlib import Path

checkpoint_dir = Path(SAVE_DIR) / "shap_checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

shap_results = []
shap_curves = []
shap_weights = []

rng = np.random.default_rng(SEED)
saved_predictions = predictions.set_index("filepath")

for idx, (_, row) in enumerate(tqdm(
    faith_samples.iterrows(),
    total=len(faith_samples),
    desc="SHAP evaluation"
)):

    perm = rng.permutation(N_REGIONS)

    for _ in range(N_RANDOM):
        rng.permutation(N_REGIONS)

    file = checkpoint_dir / f"sample_{idx:03d}.npz"

    img, _ = load_image(
        tf.constant(row["filepath"]),
        tf.constant(class_to_idx[row["label"]])
    )

    img = img.numpy()

    prob = lime_predict(img[None])[0]
    target = int(np.argmax(prob))
    confidence = float(prob[target])

    saved = saved_predictions.loc[row["filepath"]]

    assert class_names[target] == saved["predicted_class"]
    assert np.isclose(confidence, saved["confidence"], atol=1e-4)

    if file.exists():

        with np.load(file) as data:
            assert data["filepath"].item() == row["filepath"]
            assert data["target"].item() == target

            heatmap = data["weights"]
            d, i = data["curves"]
            base = float(data["base"])

    else:

        heatmap, base = make_shap_heatmap(img, target)

        assert np.isfinite(heatmap).all()

        order = perm[np.argsort(
            -heatmap.flatten()[perm],
            kind="stable"
        )]

        d, i = faithfulness_curves(img, order, target)

        error = abs(confidence - base - heatmap.sum())
        assert error < 1e-4

        temp = file.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp,
            filepath=row["filepath"],
            target=target,
            weights=heatmap,
            curves=np.asarray([d, i]),
            base=base
        )

        temp.replace(file)

    error = abs(confidence - base - heatmap.sum())

    assert error < 1e-4

    shap_results.append({
        "filepath": row["filepath"],
        "actual_class": row["label"],
        "predicted_class": class_names[target],
        "method": "SHAP",
        "deletion_auc": auc(fractions, d),
        "insertion_auc": auc(fractions, i),
        "base_value": base,
        "additivity_error": error,
        "positive_regions": int(np.sum(heatmap > 0)),
        "negative_regions": int(np.sum(heatmap < 0)),
        "zero_heatmap": bool(np.all(heatmap == 0))
    })

    shap_curves.append([d, i])
    shap_weights.append(heatmap)

    pd.DataFrame(shap_results).to_csv(
        f"{SAVE_DIR}/shap_faithfulness.csv",
        index=False
    )

shap_df = pd.DataFrame(shap_results)

np.savez_compressed(
    f"{SAVE_DIR}/shap_curves.npz",
    fractions=fractions,
    shap=np.asarray(shap_curves),
    weights=np.asarray(shap_weights)
)

print("\n--- SHAP FAITHFULNESS RESULTS ---")

display(shap_df[
    ["deletion_auc", "insertion_auc", "additivity_error"]
].describe())

print("Images evaluated:", len(shap_df))
print("Zero heatmaps:", shap_df["zero_heatmap"].sum())
print("Checkpoints saved:", len(list(checkpoint_dir.glob("sample_*.npz"))))
print("Results saved successfully!")

# CELL 37
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
import os

save_dir = Path(SAVE_DIR)

shap_file = save_dir / "shap_faithfulness.csv"
curves_file = save_dir / "shap_curves.npz"

check = pd.read_csv(shap_file)

assert len(check) == 100
assert check["filepath"].is_unique
assert check["filepath"].tolist() == faith_samples["filepath"].tolist()

with np.load(curves_file) as data:
    assert data["shap"].shape == (100, 2, 15)
    assert data["weights"].shape == (100, 7, 7)

checkpoints = list(
    (save_dir / "shap_checkpoints").glob("sample_*.npz")
)

assert len(checkpoints) == 100

backup = Path("/kaggle/working/BTP_XAI_Results_v3.zip")

files = {
    str(p.relative_to(v2)): p
    for p in v2.rglob("*")
    if p.is_file()
}

for p in save_dir.rglob("*"):
    if p.is_file():
        files[str(p.relative_to(save_dir))] = p

with ZipFile(backup, "w", ZIP_DEFLATED) as z:
    for name, file in sorted(files.items()):
        z.write(file, name)

with ZipFile(backup) as z:
    assert z.testzip() is None
    print("Total backup files:", len(z.namelist()))

print("SHAP results verified:", len(check))
print("SHAP checkpoints:", len(checkpoints))
print("Backup size (MB):", backup.stat().st_size / 1024**2)
print("V3 backup verified successfully!")

display(FileLink(os.path.relpath(backup)))

# CELL 38
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

v3 = next(
    p.parent
    for p in Path("/kaggle/input").rglob("shap_faithfulness.csv")
    if "btp-xai-results-v3" in str(p)
)

all_results = pd.concat([
    pd.read_csv(v3 / "gradcam_faithfulness.csv"),
    pd.read_csv(v3 / "lime_faithfulness.csv"),
    pd.read_csv(v3 / "shap_faithfulness.csv")
], ignore_index=True)

methods = ["Random", "Grad-CAM", "LIME", "SHAP"]

assert len(all_results) == 400
assert not all_results.duplicated(["filepath", "method"]).any()

assert all_results.groupby("filepath")["method"].nunique().eq(4).all()
assert all_results.groupby("filepath")["predicted_class"].nunique().eq(1).all()
assert all_results.groupby("filepath")["actual_class"].nunique().eq(1).all()

paired = all_results.pivot(
    index=["filepath", "actual_class"],
    columns="method",
    values=["deletion_auc", "insertion_auc"]
)

assert len(paired) == 100
assert not paired.isna().any().any()

print("Permanent V3 results verified!")
print("\nMean faithfulness scores:")

display(all_results.groupby("method")[
    ["deletion_auc", "insertion_auc"]
].agg(["mean", "std"]))

rng = np.random.default_rng(42)

labels = paired.index.get_level_values("actual_class")

indices = np.concatenate([
    rng.choice(
        np.flatnonzero(labels == c),
        size=(10000, np.sum(labels == c)),
        replace=True
    )
    for c in sorted(labels.unique())
], axis=1)

stats = []

for a, b in combinations(methods, 2):

    for metric in ["deletion_auc", "insertion_auc"]:

        if metric == "deletion_auc":
            gain = (paired[metric][a] - paired[metric][b]).to_numpy()
        else:
            gain = (paired[metric][b] - paired[metric][a]).to_numpy()

        boot = gain[indices].mean(axis=1)

        lo, hi = np.percentile(boot, [2.5, 97.5])

        stats.append({
            "Comparison": f"{b} vs {a}",
            "Metric": metric,
            "Mean improvement": gain.mean(),
            "CI lower": lo,
            "CI upper": hi,
            "Images improved (%)": (gain > 0).mean() * 100,
            "Interpretation": (
                "Positive" if lo > 0
                else "Negative" if hi < 0
                else "Inconclusive"
            )
        })

comparison_df = pd.DataFrame(stats)

display(comparison_df.round(6))

comparison_df.to_csv(
    f"{SAVE_DIR}/xai_statistical_comparison.csv",
    index=False
)

all_results.to_csv(
    f"{SAVE_DIR}/all_xai_results.csv",
    index=False
)

print("Statistical comparison completed!")

# CELL 39
rng = np.random.default_rng(42)

B = 100000
alpha = 0.05 / 12

labels = paired.index.get_level_values("actual_class")

indices = np.concatenate([
    rng.choice(
        np.flatnonzero(labels == c),
        size=(B, np.sum(labels == c)),
        replace=True
    )
    for c in sorted(labels.unique())
], axis=1)

adjusted_stats = []

for a, b in combinations(methods, 2):

    for metric in ["deletion_auc", "insertion_auc"]:

        if metric == "deletion_auc":
            gain = (
                paired[metric][a] - paired[metric][b]
            ).to_numpy()
        else:
            gain = (
                paired[metric][b] - paired[metric][a]
            ).to_numpy()

        boot = gain[indices].mean(axis=1)

        lo, hi = np.quantile(
            boot, [alpha / 2, 1 - alpha / 2]
        )

        adjusted_stats.append({
            "Comparison": f"{b} vs {a}",
            "Metric": metric,
            "Mean improvement": gain.mean(),
            "Adjusted CI lower": lo,
            "Adjusted CI upper": hi,
            "Interpretation": (
                "Positive" if lo > 0
                else "Negative" if hi < 0
                else "Inconclusive"
            )
        })

adjusted_df = pd.DataFrame(adjusted_stats)

display(adjusted_df.round(6))

adjusted_df.to_csv(
    f"{SAVE_DIR}/xai_adjusted_comparison.csv",
    index=False
)

print("Bootstrap repetitions:", B)
print("Confidence level:", (1 - alpha) * 100)
print("Adjusted statistical analysis completed!")

# CELL 40
classwise_df = all_results.groupby(
    ["actual_class", "method"]
).agg(
    images=("filepath", "count"),
    deletion_mean=("deletion_auc", "mean"),
    deletion_std=("deletion_auc", "std"),
    insertion_mean=("insertion_auc", "mean"),
    insertion_std=("insertion_auc", "std")
).reset_index()

assert len(classwise_df) == 16
assert classwise_df["images"].eq(25).all()

print("CLASS-WISE FAITHFULNESS RESULTS")
display(classwise_df.round(6))

print("\nDELETION AUC — Lower is better")
display(classwise_df.pivot(
    index="actual_class",
    columns="method",
    values="deletion_mean"
).round(6))

print("\nINSERTION AUC — Higher is better")
display(classwise_df.pivot(
    index="actual_class",
    columns="method",
    values="insertion_mean"
).round(6))

classwise_df.to_csv(
    f"{SAVE_DIR}/xai_classwise_results.csv",
    index=False
)

print("Class-wise analysis saved successfully!")

# CELL 41
from sklearn.metrics import auc

audit = []

sources = [
    ("Grad-CAM", "faithfulness_curves.npz", "gradcam"),
    ("Random", "faithfulness_curves.npz", "random"),
    ("LIME", "lime_curves.npz", "lime"),
    ("SHAP", "shap_curves.npz", "shap")
]

sample_paths = faith_samples["filepath"].tolist()

for method, filename, key in sources:

    with np.load(v3 / filename) as data:
        curves = data[key]
        x = data["fractions"]

    print(method, "curve shape:", curves.shape)

    assert curves.shape == (100, 2, 15)

    saved = all_results[
        all_results["method"] == method
    ].set_index("filepath").loc[sample_paths]

    for j, path in enumerate(sample_paths):

        d, i = curves[j]

        audit.append({
            "filepath": path,
            "method": method,
            "actual_class": saved.iloc[j]["actual_class"],
            "predicted_class": saved.iloc[j]["predicted_class"],
            "deletion_start": d[0],
            "deletion_end": d[-1],
            "insertion_start": i[0],
            "insertion_first_step": i[1],
            "insertion_end": i[-1],
            "deletion_auc_error": abs(
                auc(x, d) - saved.iloc[j]["deletion_auc"]
            ),
            "insertion_auc_error": abs(
                auc(x, i) - saved.iloc[j]["insertion_auc"]
            )
        })

audit_df = pd.DataFrame(audit)

print("\nMaximum AUC reconstruction error:")
display(audit_df.groupby("method")[
    ["deletion_auc_error", "insertion_auc_error"]
].max())

print("\nInsertion confidence by actual class:")

display(audit_df.groupby(
    ["actual_class", "method"]
)[[
    "insertion_start",
    "insertion_first_step",
    "insertion_end"
]].mean().round(6))

audit_df.to_csv(
    f"{SAVE_DIR}/faithfulness_curve_audit.csv",
    index=False
)

print("Curve audit completed!")

# CELL 42
from scipy.ndimage import gaussian_filter

baseline_results = []

for _, row in faith_samples.iterrows():

    img, _ = load_image(
        tf.constant(row["filepath"]),
        tf.constant(class_to_idx[row["label"]])
    )

    img = img.numpy()

    black = np.zeros_like(img)

    blurred = gaussian_filter(
        img, sigma=(16, 16, 0)
    )

    probs = lime_predict(
        np.stack([img, black, blurred])
    )

    target = int(np.argmax(probs[0]))

    baseline_results.append({
        "filepath": row["filepath"],
        "actual_class": row["label"],
        "predicted_class": class_names[target],
        "original_confidence": probs[0, target],
        "black_confidence": probs[1, target],
        "blurred_confidence": probs[2, target]
    })

baseline_df = pd.DataFrame(baseline_results)

print("Images evaluated:", len(baseline_df))

print("\nBaseline confidence by actual class:")

display(baseline_df.groupby("actual_class")[
    ["original_confidence",
     "black_confidence",
     "blurred_confidence"]
].mean().round(6))

baseline_df.to_csv(
    f"{SAVE_DIR}/baseline_sensitivity.csv",
    index=False
)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, image, title in zip(
    axes,
    [img, black, blurred],
    ["Original", "Black", "Blurred"]
):
    ax.imshow(np.clip(image, 0, 255).astype("uint8"))
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    f"{SAVE_DIR}/baseline_comparison.png",
    dpi=300
)
plt.show()

print("Baseline investigation completed!")

# CELL 43
LAST_CONV_LAYER = "conv5_block3_out"

grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(LAST_CONV_LAYER).output,
        model.layers[-2].output,
        model.output
    ]
)

classifier = model.layers[-1]

def make_gradcam_heatmap(rgb_image, class_index=None):

    image = tf.cast(rgb_image, tf.float32)
    image = tf.expand_dims(image, axis=0)
    image = preprocess_input(image)

    with tf.GradientTape() as tape:

        tape.watch(image)

        feature_maps, features, probabilities = grad_model(
            image, training=False
        )

        logits = (
            tf.matmul(features, classifier.kernel)
            + classifier.bias
        )

        if class_index is None:
            class_index = int(
                tf.argmax(probabilities[0]).numpy()
            )

        class_score = logits[:, class_index]

    grads = tape.gradient(class_score, feature_maps)

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    heatmap = tf.nn.relu(heatmap)

    heatmap = tf.math.divide_no_nan(
        heatmap, tf.reduce_max(heatmap)
    )

    return heatmap.numpy(), class_index


row = faith_samples.iloc[0]

img, _ = load_image(
    tf.constant(row["filepath"]),
    tf.constant(class_to_idx[row["label"]])
)

img = img.numpy()

heatmap, target = make_gradcam_heatmap(img)

rng_check = np.random.default_rng(SEED)
perm = rng_check.permutation(N_REGIONS)

order = perm[np.argsort(
    -heatmap.flatten()[perm],
    kind="stable"
)]

d, i = faithfulness_curves(img, order, target)

print("Heatmap shape:", heatmap.shape)
print("Predicted class:", class_names[target])
print("Reconstructed deletion AUC:", auc(fractions, d))
print("Reconstructed insertion AUC:", auc(fractions, i))

print("\nOriginal saved results:")

display(gradcam_results[
    (gradcam_results["filepath"] == row["filepath"]) &
    (gradcam_results["method"] == "Grad-CAM")
][["deletion_auc", "insertion_auc"]])

# CELL 44
from tqdm.auto import tqdm
from scipy.ndimage import gaussian_filter

with np.load(v3 / "lime_curves.npz") as data:
    saved_lime = data["weights"]

with np.load(v3 / "shap_curves.npz") as data:
    saved_shap = data["weights"]

original_curves = {}

for method, filename, key in sources:
    with np.load(v3 / filename) as data:
        original_curves[method] = data[key]
        assert np.allclose(data["fractions"], fractions)


def blurred_curves(image, baseline, order, target):

    deletion_images = []
    insertion_images = []

    for k in steps:

        mask = np.isin(
            region_ids, order[:k]
        )[..., None]

        deletion_images.append(
            np.where(mask, baseline, image)
        )

        insertion_images.append(
            np.where(mask, image, baseline)
        )

    batch = np.asarray(
        deletion_images + insertion_images,
        dtype=np.float32
    )

    scores = lime_predict(batch)[:, target]

    n = len(steps)

    return np.asarray([scores[:n], scores[n:]])


rng = np.random.default_rng(SEED)

blur_results = []

blur_curves_saved = {
    method: [] for method in methods
}

checkpoint_dir = Path(SAVE_DIR) / "blur_checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

for idx, row in enumerate(tqdm(
    faith_samples.itertuples(index=False),
    total=len(faith_samples),
    desc="Baseline sensitivity"
)):

    perm = rng.permutation(N_REGIONS)

    random_orders = [
        rng.permutation(N_REGIONS)
        for _ in range(N_RANDOM)
    ]

    file = checkpoint_dir / f"sample_{idx:03d}.npz"

    if file.exists():

        with np.load(file) as data:
            assert data["filepath"].item() == row.filepath
            current = data["curves"]
            errors = data["errors"]
            target = int(data["target"].item())

    else:

        img, _ = load_image(
            tf.constant(row.filepath),
            tf.constant(class_to_idx[row.label])
        )

        img = img.numpy()

        baseline = gaussian_filter(
            img, sigma=(16, 16, 0)
        )

        grad_map, target = make_gradcam_heatmap(img)

        maps = {
            "Grad-CAM": grad_map,
            "LIME": saved_lime[idx],
            "SHAP": saved_shap[idx]
        }

        orders = {
            method: [
                perm[np.argsort(
                    -heatmap.flatten()[perm],
                    kind="stable"
                )]
            ]
            for method, heatmap in maps.items()
        }

        orders["Random"] = random_orders

        current = []
        errors = []

        for method in methods:

            black_replay = np.mean([
                faithfulness_curves(img, order, target)
                for order in orders[method]
            ], axis=0)

            error = np.max(np.abs(
                black_replay - original_curves[method][idx]
            ))

            assert error < 1e-3, (
                method, idx, float(error)
            )

            errors.append(error)

            curves = np.mean([
                blurred_curves(
                    img, baseline, order, target
                )
                for order in orders[method]
            ], axis=0)

            current.append(curves)

        current = np.asarray(current)
        errors = np.asarray(errors)

        temp = file.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp,
            filepath=row.filepath,
            target=target,
            curves=current,
            errors=errors
        )

        temp.replace(file)

    for j, method in enumerate(methods):

        d, i = current[j]

        blur_curves_saved[method].append([d, i])

        blur_results.append({
            "filepath": row.filepath,
            "actual_class": row.label,
            "predicted_class": class_names[target],
            "method": method,
            "baseline": "Blurred",
            "deletion_auc": auc(fractions, d),
            "insertion_auc": auc(fractions, i),
            "black_replay_error": errors[j]
        })

    pd.DataFrame(blur_results).to_csv(
        f"{SAVE_DIR}/blurred_faithfulness.csv",
        index=False
    )

blur_df = pd.DataFrame(blur_results)

assert len(blur_df) == 400

np.savez_compressed(
    f"{SAVE_DIR}/blurred_curves.npz",
    fractions=fractions,
    **{
        method: np.asarray(curves)
        for method, curves in blur_curves_saved.items()
    }
)

print("BLURRED BASELINE RESULTS")

display(blur_df.groupby("method")[
    ["deletion_auc", "insertion_auc"]
].agg(["mean", "std"]))

print("Maximum black replay error:",
      blur_df["black_replay_error"].max())

print("Total evaluations:", len(blur_df))
print("Checkpoints:", len(list(checkpoint_dir.glob("sample_*.npz"))))
print("Baseline sensitivity experiment completed!")

# CELL 45
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
import os

save_dir = Path(SAVE_DIR)

required = [
    "xai_statistical_comparison.csv",
    "xai_adjusted_comparison.csv",
    "all_xai_results.csv",
    "xai_classwise_results.csv",
    "faithfulness_curve_audit.csv",
    "baseline_sensitivity.csv",
    "baseline_comparison.png",
    "blurred_faithfulness.csv",
    "blurred_curves.npz"
]

for name in required:
    assert (save_dir / name).is_file(), name

check = pd.read_csv(save_dir / "blurred_faithfulness.csv")

assert len(check) == 400
assert not check.duplicated(["filepath", "method"]).any()
assert check.groupby("filepath")["method"].nunique().eq(4).all()
assert check["filepath"].nunique() == 100
assert len(list(
    (save_dir / "blur_checkpoints").glob("sample_*.npz")
)) == 100

backup = Path("/kaggle/working/BTP_XAI_Results_v4.zip")

files = {
    str(p.relative_to(v3)): p
    for p in v3.rglob("*")
    if p.is_file()
}

for p in save_dir.rglob("*"):
    if p.is_file():
        files[str(p.relative_to(save_dir))] = p

with ZipFile(backup, "w", ZIP_DEFLATED) as z:
    for name, file in sorted(files.items()):
        z.write(file, name)

with ZipFile(backup) as z:
    assert z.testzip() is None
    assert set(required).issubset(z.namelist())
    print("Total backup files:", len(z.namelist()))

print("Blurred evaluations verified:", len(check))
print("Backup size (MiB):", backup.stat().st_size / 1024**2)
print("V4 backup verified successfully!")

display(FileLink(os.path.relpath(backup)))

# CELL 46
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

SAVE_DIR = "/kaggle/working/btp_results"

candidates = [
    p.parent
    for p in Path("/kaggle/input").rglob("blurred_faithfulness.csv")
    if "btp-xai-results-v4" in str(p)
]

source = candidates[0] if candidates else Path(SAVE_DIR)

print("Reading results from:", source)
print("Permanent V4 attached:", bool(candidates))

blur_df = pd.read_csv(source / "blurred_faithfulness.csv")
black_df = pd.read_csv(source / "all_xai_results.csv")

methods = ["Random", "Grad-CAM", "LIME", "SHAP"]

keys = [
    "filepath", "method",
    "actual_class", "predicted_class"
]

assert len(blur_df) == len(black_df) == 400

for data in [blur_df, black_df]:
    assert not data.duplicated(["filepath", "method"]).any()

assert set(map(tuple, blur_df[keys].to_numpy())) == \
       set(map(tuple, black_df[keys].to_numpy()))

blur_paired = blur_df.pivot(
    index=["filepath", "actual_class"],
    columns="method",
    values=["deletion_auc", "insertion_auc"]
)

assert len(blur_paired) == 100
assert not blur_paired.isna().any().any()

rng = np.random.default_rng(42)

B = 100000
alpha = 0.05 / 12

labels = blur_paired.index.get_level_values("actual_class")

indices = np.concatenate([
    rng.choice(
        np.flatnonzero(labels == c),
        size=(B, np.sum(labels == c)),
        replace=True
    )
    for c in sorted(labels.unique())
], axis=1)

blur_stats = []

for a, b in combinations(methods, 2):

    for metric in ["deletion_auc", "insertion_auc"]:

        if metric == "deletion_auc":
            gain = (
                blur_paired[metric][a]
                - blur_paired[metric][b]
            ).to_numpy()
        else:
            gain = (
                blur_paired[metric][b]
                - blur_paired[metric][a]
            ).to_numpy()

        boot = gain[indices].mean(axis=1)

        lo, hi = np.quantile(
            boot, [alpha / 2, 1 - alpha / 2]
        )

        blur_stats.append({
            "Comparison": f"{b} vs {a}",
            "Metric": metric,
            "Mean improvement": gain.mean(),
            "Adjusted CI lower": lo,
            "Adjusted CI upper": hi,
            "Images improved (%)": (gain > 0).mean() * 100,
            "Interpretation": (
                "Positive" if lo > 0
                else "Negative" if hi < 0
                else "Inconclusive"
            )
        })

blur_stats_df = pd.DataFrame(blur_stats)

display(blur_stats_df.round(6))

blur_stats_df.to_csv(
    f"{SAVE_DIR}/blurred_statistical_comparison.csv",
    index=False
)

print("Bootstrap repetitions:", B)
print("Confidence level:", (1 - alpha) * 100)
print("Blurred statistical analysis completed!")

# CELL 47
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink

old = Path("/kaggle/working/BTP_XAI_Results_v4.zip")
new = Path("/kaggle/working/BTP_XAI_Results_v5.zip")

stats_file = Path(SAVE_DIR) / "blurred_statistical_comparison.csv"

assert old.is_file()
assert stats_file.is_file()
assert len(pd.read_csv(stats_file)) == 12

with ZipFile(old, "r") as src:
    assert src.testzip() is None

    with ZipFile(new, "w", ZIP_DEFLATED) as dst:
        for name in src.namelist():
            if name != stats_file.name:
                dst.writestr(name, src.read(name))

        dst.write(stats_file, stats_file.name)

with ZipFile(new) as z:
    assert z.testzip() is None
    assert stats_file.name in z.namelist()

    print("Total backup files:", len(z.namelist()))

print("Backup size (MiB):", new.stat().st_size / 1024**2)
print("V5 backup verified successfully!")

display(FileLink(new.name))

# CELL 48

import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

v5 = next(
    (
        p.parent
        for p in Path("/kaggle/input").rglob(
            "blurred_statistical_comparison.csv"
        )
        if "btp-xai-results-v5" in str(p)
    ),
    None
)

assert v5 is not None, "V5 dataset is not attached yet"

black = pd.read_csv(v5 / "all_xai_results.csv")
blurred = pd.read_csv(v5 / "blurred_faithfulness.csv")

assert len(black) == len(blurred) == 400

print("Permanent V5 backup readable!")

metrics = ["deletion_auc", "insertion_auc"]

p1 = black.pivot(
    index=["filepath", "actual_class"],
    columns="method",
    values=metrics
)

p2 = blurred.pivot(
    index=["filepath", "actual_class"],
    columns="method",
    values=metrics
)

assert p1.index.equals(p2.index)
assert len(p1) == 100
assert not p1.isna().any().any()
assert not p2.isna().any().any()

rng = np.random.default_rng(42)

B = 100000
alpha = 0.05 / 6

labels = p1.index.get_level_values("actual_class")

indices = np.concatenate([
    rng.choice(
        np.flatnonzero(labels == c),
        size=(B, np.sum(labels == c)),
        replace=True
    )
    for c in sorted(labels.unique())
], axis=1)

results = []

for a, b in combinations(["Grad-CAM", "SHAP", "LIME"], 2):

    for metric in metrics:

        sign = -1 if metric == "deletion_auc" else 1

        gain_black = sign * (
            p1[metric][b] - p1[metric][a]
        ).to_numpy()

        gain_blur = sign * (
            p2[metric][b] - p2[metric][a]
        ).to_numpy()

        change = gain_black - gain_blur

        boot = change[indices].mean(axis=1)

        lo, hi = np.quantile(
            boot, [alpha / 2, 1 - alpha / 2]
        )

        results.append({
            "Comparison": f"{b} vs {a}",
            "Metric": metric,
            "Black improvement": gain_black.mean(),
            "Blurred improvement": gain_blur.mean(),
            "Difference": change.mean(),
            "CI lower": lo,
            "CI upper": hi,
            "Interpretation": (
                "Baseline-dependent difference"
                if lo > 0 or hi < 0
                else "Inconclusive"
            )
        })

interaction_df = pd.DataFrame(results)

display(interaction_df.round(6))

interaction_df.to_csv(
    f"{SAVE_DIR}/baseline_interaction_analysis.csv",
    index=False
)

print("Confidence level:", (1-alpha)*100)
print("Interaction analysis completed!")


# CELL 49
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
import os

out = Path(SAVE_DIR)
out.mkdir(parents=True, exist_ok=True)

methods = ["Random", "Grad-CAM", "LIME", "SHAP"]

# Compare black and blurred baseline results
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x = np.arange(len(methods))

for ax, metric, title in zip(
    axes,
    ["deletion_auc", "insertion_auc"],
    ["Deletion AUC (Lower is better)",
     "Insertion AUC (Higher is better)"]
):

    a = black.groupby("method")[metric].mean().loc[methods]
    b = blurred.groupby("method")[metric].mean().loc[methods]

    ax.bar(x - 0.18, a, 0.36, label="Black")
    ax.bar(x + 0.18, b, 0.36, label="Blurred")

    ax.set_xticks(x, methods)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean AUC")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    out / "final_baseline_comparison.png",
    dpi=300, bbox_inches="tight"
)

plt.show()

# Interaction analysis forest plot
r = interaction_df.copy()

fig, ax = plt.subplots(figsize=(10, 5))

for j, row in r.iterrows():

    m = row["Difference"]
    lo = row["CI lower"]
    hi = row["CI upper"]

    ax.errorbar(
        m, j,
        xerr=[[m-lo], [hi-m]],
        fmt="o",
        capsize=4,
        color="green" if lo > 0 or hi < 0 else "orange"
    )

ax.axvline(0, color="black", linestyle="--")

ax.set_yticks(
    range(len(r)),
    r["Comparison"] + " | " + r["Metric"]
)

ax.invert_yaxis()
ax.set_xlabel("Black - blurred improvement")
ax.set_title("Baseline Interaction Analysis")
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    out / "baseline_interaction_plot.png",
    dpi=300, bbox_inches="tight"
)

plt.show()

# Final research backup
old = Path("/kaggle/working/BTP_XAI_Results_v5.zip")
new = Path("/kaggle/working/BTP_XAI_Results_v6.zip")

extra = [
    "baseline_interaction_analysis.csv",
    "final_baseline_comparison.png",
    "baseline_interaction_plot.png"
]

for name in extra:
    assert (out / name).is_file()

with ZipFile(old) as src:
    assert src.testzip() is None

    with ZipFile(new, "w", ZIP_DEFLATED) as dst:

        for name in src.namelist():
            if name not in extra:
                dst.writestr(name, src.read(name))

        for name in extra:
            dst.write(out / name, name)

with ZipFile(new) as z:
    assert z.testzip() is None
    assert set(extra).issubset(z.namelist())
    print("Total backup files:", len(z.namelist()))

print("Final graphs saved successfully!")
print("V6 backup verified successfully!")

display(FileLink(os.path.relpath(new)))

# CELL 50
from pathlib import Path

v6 = next(
    (
        p.parent
        for p in Path("/kaggle/input").rglob(
            "baseline_interaction_analysis.csv"
        )
        if "btp-xai-results-v6" in str(p)
    ),
    None
)

assert v6 is not None, "V6 is not attached yet"

required = [
    "all_xai_results.csv",
    "blurred_faithfulness.csv",
    "xai_adjusted_comparison.csv",
    "blurred_statistical_comparison.csv",
    "baseline_interaction_analysis.csv",
    "final_baseline_comparison.png",
    "baseline_interaction_plot.png"
]

for name in required:
    assert (v6 / name).is_file(), name
    print("Verified:", name)

print("\nPermanent V6 backup verified!")
print("Total files:", sum(
    p.is_file() for p in v6.rglob("*")
))

# CELL 52
# Load pretrained ResNet50
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Build our custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)

predictions = Dense(
    len(class_names),
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

# Configure the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())

model.summary()

print("\nModel built successfully!")

# CELL 54
import os
from tensorflow.keras.callbacks import CSVLogger

SAVE_DIR = "/kaggle/working/btp_results"

os.makedirs(SAVE_DIR, exist_ok=True)

callbacks_phase1 = [

    ModelCheckpoint(
        filepath=f"{SAVE_DIR}/phase1_best.keras",
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    CSVLogger(
        f"{SAVE_DIR}/phase1_history.csv"
    )
]

print("Training callbacks configured successfully!")
print("Output directory:", SAVE_DIR)

# CELL 55
EPOCHS_PHASE1 = 25

print("Starting Phase 1: Feature Extraction")

history_phase1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks_phase1,
    verbose=1
)

print("\nPhase 1 training completed!")
print("Best model saved at:")
print(f"{SAVE_DIR}/phase1_best.keras")

# CELL 57
# Phase 2: Fine-tuning ResNet50

base_model.trainable = True

# Unfreeze the final convolutional stage
for layer in base_model.layers:
    layer.trainable = (
        layer.name.startswith("conv5_")
        and not isinstance(layer, BatchNormalization)
    )

# Recompile with a smaller learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_phase2 = [
    ModelCheckpoint(
        filepath=f"{SAVE_DIR}/phase2_best.keras",
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    CSVLogger(
        f"{SAVE_DIR}/phase2_history.csv"
    )
]

print("Trainable parameters:",
      sum(np.prod(w.shape) for w in model.trainable_weights))

print("Starting Phase 2: Fine-tuning")

history_phase2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks_phase2,
    verbose=1
)

print("Phase 2 training completed!")

# CELL 58
# Compare Phase 1 and Phase 2

results = []

for phase in ["phase1", "phase2"]:

    candidate = tf.keras.models.load_model(
        f"{SAVE_DIR}/{phase}_best.keras"
    )

    val_loss, val_acc = candidate.evaluate(
        val_ds, verbose=0
    )

    results.append({
        "Phase": phase,
        "Validation Loss": val_loss,
        "Validation Accuracy (%)": val_acc * 100
    })

    del candidate

comparison_df = pd.DataFrame(results)

display(comparison_df)

# Select model based on minimum validation loss
best_index = comparison_df["Validation Loss"].idxmin()

best_phase = comparison_df.loc[best_index, "Phase"]

# Load selected final model
model = tf.keras.models.load_model(
    f"{SAVE_DIR}/{best_phase}_best.keras"
)

# Save final selected model
model.save(f"{SAVE_DIR}/final_resnet50.keras")

comparison_df.to_csv(
    f"{SAVE_DIR}/model_comparison.csv",
    index=False
)

print("Selected model:", best_phase)
print("Final model saved successfully!")

# CELL 59
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Generate predictions on unseen test images
y_prob = model.predict(test_ds, verbose=1)

# Convert probabilities into predicted classes
y_pred = np.argmax(y_prob, axis=1)

# Actual class labels
y_true = test_df["label"].map(class_to_idx).to_numpy()

assert len(y_true) == len(y_pred)

# Calculate test accuracy
test_acc = accuracy_score(y_true, y_pred)

print("\n--- FINAL TEST RESULTS ---")
print(f"Test Accuracy: {test_acc * 100:.2f}%")
print("Total test images:", len(y_true))
print("Correct predictions:", np.sum(y_true == y_pred))
print("Incorrect predictions:", np.sum(y_true != y_pred))

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

display(report_df)

report_df.to_csv(
    f"{SAVE_DIR}/classification_report.csv"
)

# Confusion matrix
cm = confusion_matrix(
    y_true, y_pred,
    labels=range(len(class_names))
)

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
).plot(ax=ax, cmap="Blues")

plt.title("ResNet50 - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    f"{SAVE_DIR}/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save individual predictions
predictions_df = test_df.copy()

predictions_df["predicted_class"] = [
    class_names[i] for i in y_pred
]

predictions_df["confidence"] = np.max(y_prob, axis=1)
predictions_df["correct"] = y_true == y_pred

predictions_df.to_csv(
    f"{SAVE_DIR}/test_predictions.csv",
    index=False
)

print("\nAll evaluation results saved successfully!")

# CELL 60
from pathlib import Path
import shutil

SAVE_DIR = "/kaggle/working/btp_results"

Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

# Locate the uploaded checkpoint
checkpoints = list(
    Path("/kaggle/input").rglob("phase1_best.keras")
)

assert len(checkpoints) == 1, "Expected exactly one checkpoint"

checkpoint_path = checkpoints[0]

# Restore checkpoint into working directory
shutil.copy2(
    checkpoint_path,
    f"{SAVE_DIR}/phase1_best.keras"
)

# Restore training history
history_files = list(
    checkpoint_path.parent.rglob("phase1_history.csv")
)

if history_files:
    shutil.copy2(
        history_files[0],
        f"{SAVE_DIR}/phase1_history.csv"
    )

print("Checkpoint found:", checkpoint_path)
print("Checkpoint size (MB):",
      round(checkpoint_path.stat().st_size / 1024**2, 2))

print("Phase 1 checkpoint restored successfully!")

# CELL 61
# Unfreeze the last ~30 layers of ResNet50 for fine-tuning
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False  # keep early layers frozen, only unfreeze the last 30

# Use a much smaller learning rate — important, prevents destroying pretrained weights
from tensorflow.keras.optimizers import Adam
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])

model.summary()

# CELL 62
fine_tune_history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15  # additional epochs on top of what you already did
)

# CELL 64
model.save('brain_tumor_resnet50.h5')
from google.colab import files
files.download('brain_tumor_resnet50.h5')  # downloads to your computer as backup

# CELL 66
import cv2

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), pred_index.numpy() if hasattr(pred_index, 'numpy') else pred_index


def display_gradcam(img_path, model, last_conv_layer_name):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap, pred_idx = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

    original = np.uint8(img_array[0] * 255)
    superimposed = cv2.addWeighted(original, 0.6, heatmap_colored, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original); axes[0].set_title('Original'); axes[0].axis('off')
    axes[1].imshow(heatmap_resized, cmap='jet'); axes[1].set_title('Grad-CAM Heatmap'); axes[1].axis('off')
    axes[2].imshow(superimposed); axes[2].set_title(f'Overlay\nPredicted: {class_names[pred_idx]}'); axes[2].axis('off')
    plt.tight_layout()
    plt.show()

# CELL 68
for layer in model.layers[-10:]:
    print(layer.name)

# CELL 69
# Pick a test image and visualize Grad-CAM on it
sample_class = class_names[0]
sample_folder = os.path.join(test_dir, sample_class)
sample_img = os.path.join(sample_folder, os.listdir(sample_folder)[0])

display_gradcam(sample_img, model, 'conv5_block3_out')  # change layer name if needed

# CELL 71
print(model.evaluate(test_gen)[1])
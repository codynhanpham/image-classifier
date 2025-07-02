# Image Classifier

This is a relatively simple project that utilizes the [`fastembed`](https://docs.rs/fastembed/latest/fastembed/) crate to perform image embedding and the [`hora`](https://github.com/hora-search/hora) crate to perform nearest neighbor search in the embedding space. Currently, the program is pinned to use the [`Qdrant/Unicom-ViT-B-32`](https://huggingface.co/Qdrant/Unicom-ViT-B-32) embedding model for a good balance of embedding speed and retrieval accuracy.

From a traditional image processing perspective, think of this as a better, more versatile image hashing algorithm that is also optimized for nearest neighbor search.

## How it works
It is as simple as it could be:

1. Given a training dataset of labeled images, generate an embedding for each image using a pre-trained model.
2. Save the generated embeddings to a "model" file. This file contains the labels as well as the embeddings from the training set.
3. Using the same pre-trained embedding model, generate embeddings for a new set (could be unseen) of query images in the same embedding space as the training set.
4. Load the "model" file for the embedding + labels. Perform nearest neighbor search on each query image to find the top K nearest labeled neighbors in the embedding space.
5. A majority vote between the K nearest neighbors is performed, scaled by the `-log10` of the distance to the query image.
    > If a label within the top K neighbors has a distance > 1 to the query image (i.e. sufficiently different, or low classification confidence), it is effectively ignored, returning an empty label.
6. The majority label is returned for each query image as the classification result. If there is no nearby label for the query image, an empty label (empty string) is returned.

## Usage
Typically, this is a two-step process:
1. Create a classifier for your use case
2. Use the classifier to classify unseen images

### Get the app
You can get the pre-built binaries from the [releases page](https://github.com/codynhanpham/image-classifier/releases) or build it from source.

```bash
git clone https://github.com/codynhanpham/image-classifier.git
cd image-classifier
cargo build --release
```

<br>

### Create a classifier
Before creating a classifier, you will need to prepare a dataset. The number of images in the dataset would depend on the complexity of the classification task. If possible, aim for at least 500 images per category.

You will also need to split the dataset into a **training set** and a **validation set**. The **validation set** will be used for evaluating the classifier's performance, and is typically about 15-20% of the total dataset.

Organize your dataset as follows. In your `dataset/` root folder, there should be a `train/` folder and a `test/` folder. You can also name them `samples/` and `validation/`, respectively. Each of these folders should contain subfolders for classification categories. Categories appeared in the **training set** must also be present in the **validation set**. The images in each category should be unique to that category. For better performance, use PNG or JPEG images that are less than `1024x1024` pixels.

```
dataset/ (can be named anything)
├── train/ (or samples/)
│   ├── category1/ (your 1st category name)
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── category2/ (your 2nd category name)
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── ...
└── test/ (or validation/)
    ├── category1/ (your 1st category name)
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    ├── category2/ (your 2nd category name)
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── ...
```

After the dataset is created, generate the classifier embeddings using the following command:

```bash
image-classifier --dataset /path/to/dataset/

# Or build and run directly from the source code
cargo run --release -- --dataset /path/to/dataset/
```

This will generate a `embeddings.bin` file in the `dataset/` root folder.

<br>

### Classify images
Once the classifier is created, you can use it to classify similar images.

```bash
image-classifier --model /path/to/embeddings.bin --query /path/to/query/images1.png /path/to/query/images2.png ...

# Or build and run directly from the source code
cargo run --release -- --model /path/to/embeddings.bin --query /path/to/query/images1.png /path/to/query/images2.png ...
```

Note that you can provide multiple query images at once, separated by spaces. This will be significantly faster as the embedding model and the classifier only need to be loaded once.
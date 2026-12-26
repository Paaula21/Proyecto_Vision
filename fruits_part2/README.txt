UMA Computer Vision final project - Part 2: fruit counting from a sequence.
train/sequences.json: the sequences and categories (the input format of main.py count, with the seq_XX folders).
train/counts.json: ground truth, the number of fruits of each species in each sequence.
train/seq_XX/images: the frames, in order. seq_XX/cameras.json: intrinsics and camera pose of every frame.
train/seq_XX/annotations.json: COCO instance masks of every frame, with fruit_id.
train/seq_XX/fruits.json: 3D center, size and species of every fruit on the tree.
See the Part 2 page on the Virtual Campus for the details.

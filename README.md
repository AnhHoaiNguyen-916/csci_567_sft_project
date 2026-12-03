Project execution steps:

1. activate the virtual env
2. run pip install -r requirements.txt to install all dependencies

3. run this to install CIFAR-10-C dataset into the data/ inside project hierarchical structure:
curl -L -C - -o data/CIFAR-10-C.tar "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"

4. run this to decompress the CIFAR-10-C.tar to get 2 input & output-level distribution shift dataset:
tar -xf data/CIFAR-10-C.tar -C data/ CIFAR-10-C/labels.npy CIFAR-10-C/defocus_blur.npy

5. for model.py: The first time you run the function load_base_model, RobustBench downloads
`Standard.pt` (~140 MB) into `checkpoints` directory inside the project and caches it for future runs.


## Standard libraries
import os
import math
import numpy as np

## Imports for plotting
import matplotlib.pyplot as plt
# plt.set_cmap('cividis')

## PyTorch
import torch

# Torchvision
import torchvision

# PyTorch Lightning
# try:
import lightning as pl
# except ModuleNotFoundError: # Google Colab does not have PyTorch Lightning installed by default. Hence, we do it here if necessary
#     !pip install --quiet lightning>=1.4
#     import lightning as pl
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint


# Path to the folder where the pretrained models are saved
CHECKPOINT_PATH = "./saved_models"
# Create checkpoint path if it doesn't exist yet
os.makedirs(CHECKPOINT_PATH, exist_ok=True)

# set up hardware acceleration
## Ensure that all operations are deterministic on GPU (if used) for reproducibility
torch.backends.cudnn.determinstic = True
torch.backends.cudnn.benchmark = False

## Fetching the device that will be used throughout this notebook
device = torch.device("cpu") if not torch.cuda.is_available() else torch.device("cuda:0")
print("Using device", device)

def show_imgs(imgs):
    num_imgs = imgs.shape[0] if isinstance(imgs, torch.Tensor) else len(imgs)
    nrow = min(num_imgs, 4)
    ncol = int(math.ceil(num_imgs/nrow))
    imgs = torchvision.utils.make_grid(imgs, nrow=nrow, pad_value=128)
    imgs = imgs.clamp(min=0, max=255)
    np_imgs = imgs.cpu().numpy()
    plt.figure(figsize=(1.5*nrow, 1.5*ncol))
    plt.imshow(np.transpose(np_imgs, (1,2,0)), interpolation='nearest')
    plt.axis('off')
    plt.show()
    plt.close()



# define pretty plotting function
def plot_mask(mask, title = "Mask"):
    # plot the mask
    _, ax = plt.subplots(figsize=(3, 3))
    ax.pcolormesh(mask, edgecolors='grey', linewidth=2)
    ax = plt.gca()
    ax.set_aspect('equal')
    ax.invert_yaxis() # pcolormesh inverts the y-axis compared to imshow.
    ax.set_xticks([])
    ax.set_yticks([])
    plt.title(title)
    plt.show()


def show_center_recep_field(img, out):
    """
    Calculates the gradients of the input with respect to the output center pixel,
    and visualizes the overall receptive field.
    Inputs:
        img - Input image for which we want to calculate the receptive field on.
        out - Output features/loss which is used for backpropagation, and should be
              the output of the network/computation graph.
    """
    # Determine gradients
    loss = out[0,:,img.shape[2]//2,img.shape[3]//2].sum() # L1 loss for simplicity
    loss.backward(retain_graph=True) # Retain graph as we want to stack multiple layers and show the receptive field of all of them
    img_grads = img.grad.abs()
    img.grad.fill_(0) # Reset grads

    # Plot receptive field
    img = img_grads.squeeze().cpu().numpy()
    _, ax = plt.subplots(1,2)
    ax[0].imshow(img)
    ax[1].imshow(img>0)
    # Mark the center pixel in red if it doesn't have any gradients (should be the case for standard autoregressive models)
    show_center = (img[img.shape[0]//2,img.shape[1]//2] == 0)
    if show_center:
        center_pixel = np.zeros(img.shape + (4,))
        center_pixel[center_pixel.shape[0]//2,center_pixel.shape[1]//2,:] = np.array([1.0, 0.0, 0.0, 1.0])
    for i in range(2):
        ax[i].axis('off')
        if show_center:
            ax[i].imshow(center_pixel)
    ax[0].set_title("Weighted receptive field")
    ax[1].set_title("Binary receptive field")
    plt.show()
    plt.close()


def train_model(model_class, max_epochs, train_loader, val_loader, test_loader, resume_from_ckpt=None, **kwargs):
    """
    This is a training-loop build with Pytorch lightning.
    This method either loads a pre-trained model, resumes training, or starts training from scratch.

    - It will load a pre-trained model if it finds a checkpoint at CHECKPOINT_PATH and return it.
        - The name of the checkpoint file is based on the class name of `model_class`
        - E.g. the filename the PixelCNN class will be "PixelCNN.ckpt"
    - It will try to resume training if resume_from_ckpt is not None
    - It will start training the model from scratch if none of the above a given.

    During training lightning will save checkpoints when ever it reaches a lower validation loss.

    @resume_from_ckpt: filename of checkpoint file at CHECKPOINT_PATH.
        If provided training will resume from that checkpoint on. 
    @kwargs: parameters passed to the model.
    """

    # Lighting callbacks for checkpointing.
    # These are priodically called by the trainer to save model weights as well as optimizer states, etc.,
    callback_checkpoint_best = ModelCheckpoint(
        save_weights_only=False, # saves model weights as well as optimizer states, etc., 
        monitor="val_nll", # monitor validation loss to decide when to create checkpoint
        mode="min", # create new checkpoint if validation loss is lower than before.
        filename='{epoch}',
        save_on_train_epoch_end=False,
        save_last=True)

    # define PyTorch Lightning trainer
    trainer = pl.Trainer(default_root_dir=os.path.join(CHECKPOINT_PATH, model_class.__name__),
                         accelerator='gpu' if str(device).startswith('cuda') else 'cpu',
                         max_epochs=max_epochs,
                         callbacks=[
                            callback_checkpoint_best,
                            LearningRateMonitor('epoch')])

    # load exsisting model, resume training, or start training from scratch
    result = None
    ## load pretrained model if it exsists
    pretrained_filename = os.path.join(CHECKPOINT_PATH, f'{model_class.__name__}.ckpt')
    if os.path.isfile(pretrained_filename):
        print(f'\nfound pretrained {model_class.__name__}, loading...\n')
        model = model_class.load_from_checkpoint(pretrained_filename)
        ckpt = torch.load(pretrained_filename, map_location=device)
        result = ckpt.get("result", None)
    ## or resume from a checkpoint if given
    elif resume_from_ckpt:
        print(f'\nresume training of {model_class.__name__}\n')
        ckpt = os.path.join(CHECKPOINT_PATH, resume_from_ckpt)
        model = model_class(**kwargs)
        trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt)
    ## or train from scratch
    else:
        print(f'\ntrain {model_class.__name__} from scratch\n')
        model = model_class(**kwargs)
        trainer.fit(model, train_loader, val_loader)

    # Test best model on validation and test set
    model = model.to(device)
    if result is None:
        val_result = trainer.test(model, val_loader, verbose=False)
        test_result = trainer.test(model, test_loader, verbose=False)
        result = {'test': test_result, 'val': val_result}
    
    return model, result
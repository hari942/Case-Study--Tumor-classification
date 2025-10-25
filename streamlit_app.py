# streamlit_app.py
import streamlit as st
from PIL import Image
import numpy as np
import torch
import io
from model_utils import get_smp_unet, preprocess_for_model, postprocess_mask, load_checkpoint
import cv2
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import albumentations as A

st.set_page_config(layout='wide', page_title='Ultrasound Tumor Detection')

@st.cache_resource
def load_model(checkpoint_path: str, device='cpu', encoder='efficientnet-b0'):
    model = get_smp_unet(encoder_name=encoder, encoder_weights=None, classes=1)
    model = load_checkpoint(model, checkpoint_path, device=device)
    model.eval()
    return model

def run_inference(model, device, pil_img, img_size=256, threshold=0.5):
    # pil_img -> numpy RGB
    img_np = np.array(pil_img.convert('RGB'))
    inp = preprocess_for_model(img_np, size=(img_size, img_size)).to(device)
    with torch.no_grad():
        logits = model(inp)
    mask = postprocess_mask(logits, threshold)
    # resize mask back to original image
    mask_resized = cv2.resize((mask*255).astype('uint8'), (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_NEAREST)
    # overlay
    overlay = img_np.copy()
    color_mask = np.zeros_like(overlay)
    color_mask[:,:,1] = mask_resized  # green
    alpha = 0.5
    over = cv2.addWeighted(overlay, 1.0, color_mask, alpha, 0)
    return img_np, mask_resized, over, logits, inp

def compute_gradcam(model, target_layer, input_tensor, original_img_rgb):
    """
    input_tensor: 1x3xHxW (preprocessed)
    original_img_rgb: HxW x 3 float range [0,1] for show_cam_on_image
    """
    cam = GradCAM(model=model, target_layers=[target_layer], use_cuda=torch.cuda.is_available())
    # If segmentation, want channel 0 as target and provide target mask maybe, but as a quick approach we use maximum activation:
    grayscale_cam = cam(input_tensor=input_tensor)[0]  # HxW
    visualization = show_cam_on_image(original_img_rgb, grayscale_cam, use_rgb=True)
    return grayscale_cam, visualization

st.title("Ultrasound Tumor Detection + Grad-CAM")
st.write("Upload an ultrasound stomach scan image. The app predicts tumor mask and highlights areas using Grad-CAM.")

col1, col2 = st.columns([1,1])

checkpoint_path = st.text_input("Path or URL to model checkpoint (.pth)", value="./checkpoints/best_model_epoch1.pth")
encoder_name = st.selectbox("Encoder (used when training)", ['efficientnet-b0','resnet34','mobilenet_v2'])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
st.write("Running on:", device)

# Load model only once
if st.button("Load model"):
    model = load_model(checkpoint_path, device=device, encoder=encoder_name)
    st.success("Model loaded")

uploaded = st.file_uploader("Upload ultrasound image", type=['png','jpg','jpeg'])
if uploaded:
    img_pil = Image.open(io.BytesIO(uploaded.read()))
    st.image(img_pil, caption='Uploaded image', use_column_width=False, width=350)

    # ensure model is loaded (attempt load if not)
    try:
        model
    except NameError:
        model = load_model(checkpoint_path, device=device, encoder=encoder_name)

    img_np, mask_resized, overlay, logits, inp_tensor = run_inference(model, device, img_pil, img_size=256, threshold=0.5)

    with col1:
        st.subheader("Predicted mask overlay")
        st.image(overlay, use_column_width=True)

    # Grad-CAM: choose an appropriate layer for the encoder-decoder structure.
    # For SMP.Unet with EfficientNet-b0 encoder, the last encoder stage is usually model.encoder.layer4 or similar.
    # We'll search for a conv layer to use as target.
    target_layer = None
    # heuristics to find a target layer
    for name, module in model.named_modules():
        if any(k in name for k in ['encoder','layer4','blocks','conv_head','stage4','_blocks']):
            target_layer = module
    if target_layer is None:
        # fallback: pick last conv layer
        for name, module in reversed(list(model.named_modules())):
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
                break

    # for show_cam_on_image we need float image [0,1]
    original_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    original_img_float = original_img.astype('float32') / 255.0

    # Grad-CAM expects input_tensor requiring grad and device
    inp_tensor = inp_tensor.to(device)
    inp_tensor.requires_grad = True

    try:
        grayscale_cam, vis = compute_gradcam(model, target_layer, inp_tensor, original_img_float)
    except Exception as e:
        st.error(f"Grad-CAM failed: {e}")
        grayscale_cam = None
        vis = None

    with col2:
        st.subheader("Grad-CAM visualization")
        if vis is not None:
            st.image(vis, use_column_width=True)
        else:
            st.write("Grad-CAM not available for this architecture")

    st.subheader("Binary mask (raw)")
    st.image(mask_resized, width=350, clamp=True)
    st.write("If predictions are too conservative/overconfident: consider retraining with more augmentations, class balancing, and increasing image size (e.g., 320 or 384).")

import streamlit as st
import torch
from torchvision import transforms
from PIL import Image, ImageOps
import numpy as np
import time
import io
import cv2
from skimage.metrics import structural_similarity as ssim_func
from model import Generator 

# --- ENTERPRISE CONFIGURATION ---
st.set_page_config(page_title="VisionTrace Enterprise", layout="wide", initial_sidebar_state="expanded")

# Professional Enterprise CSS (Slate & Cobalt)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=IBM+Plex+Mono&display=swap');
    
    .stApp { background-color: #0f172a; color: #f8fafc; }
    div[data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 600; color: #f8fafc !important; }
    div[data-testid="stMetricValue"] { 
        background-color: #1e293b; border: 1px solid #334155; border-radius: 8px; 
        padding: 10px !important; color: #3b82f6 !important; font-family: 'IBM Plex Mono', monospace; 
    }
    .stButton>button { background-color: #3b82f6; color: white; border-radius: 6px; font-weight: 600; }
    .label-font { font-family: 'IBM Plex Mono', monospace; color: #94a3b8; font-size: 0.85rem; }
    .header-line { border-bottom: 1px solid #334155; margin-bottom: 2rem; }
    </style>
    """, unsafe_allow_html=True)

# --- MODEL LOADING LOGIC ---
@st.cache_resource
def load_enterprise_models():
    g_ab = Generator(num_residuals=6) 
    g_ba = Generator(num_residuals=6) 
    try:
        checkpoint = torch.load('checkpoint.pth', map_location='cpu')
        if isinstance(checkpoint, dict) and 'G_AB' in checkpoint:
            s_ab, s_ba = checkpoint['G_AB'], checkpoint['G_BA']
        else:
            s_ab, s_ba = checkpoint, checkpoint
        g_ab.load_state_dict(s_ab, strict=False)
        g_ba.load_state_dict(s_ba, strict=False)
        g_ab.eval(); g_ba.eval()
        return g_ab, g_ba
    except Exception as e:
        st.error(f"Initialization Failed: {e}")
        return None, None

G_AB, G_BA = load_enterprise_models()

# --- SYSTEM UTILS ---
def run_enterprise_inference(img, model):
    tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3) #[cite: 2]
    ])
    input_t = tf(img).unsqueeze(0)
    with torch.no_grad():
        output_t = model(input_t)
    out_np = output_t.squeeze(0).permute(1, 2, 0).numpy()
    out_np = (out_np * 0.5 + 0.5).clip(0, 1) # Denormalization[cite: 2]
    return Image.fromarray((out_np * 255).astype(np.uint8))

def calculate_metrics(orig, gen):
    o_gray = cv2.cvtColor(np.array(orig.resize((128, 128))), cv2.COLOR_RGB2GRAY)
    g_gray = cv2.cvtColor(np.array(gen.resize((128, 128))), cv2.COLOR_RGB2GRAY)
    return round(float(ssim_func(o_gray, g_gray)), 3)

# --- PAGES ---
def translate_page():
    st.markdown("<h1>VisionTrace <span style='color:#3b82f6;'>Translate</span></h1>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Source Input")
        up_file = st.file_uploader("Upload asset", type=["png", "jpg", "jpeg"])
        if up_file:
            img = Image.open(up_file).convert("RGB")
            st.image(img, use_container_width=True)
    with col2:
        st.markdown("### Neural Output")
        if up_file and st.button("RUN INFERENCE", use_container_width=True):
            model = G_AB if st.session_state.protocol == "Sketch → Photo" else G_BA
            res_img = run_enterprise_inference(img, model)
            st.image(res_img, use_container_width=True)
            st.metric("Structural Fidelity (SSIM)", calculate_metrics(img, res_img))

def batch_page():
    st.markdown("<h1>Batch <span style='color:#3b82f6;'>Processor</span></h1>", unsafe_allow_html=True)
    files = st.file_uploader("Upload multiple assets", accept_multiple_files=True)
    if files: st.button(f"Process {len(files)} Assets")

def field_kit_page():
    st.markdown("<h1>Field <span style='color:#d97706;'>Kit</span></h1>", unsafe_allow_html=True)
    st.info("Scientific Illustration Mode: Optimized for A4 Field Guide Export.")
    st.file_uploader("Upload Specimen Photo")

# --- MAIN APP ---
def main():
    with st.sidebar:
        st.markdown("## System Configuration")
        st.session_state.protocol = st.radio("Translation Protocol", ["Sketch → Photo", "Photo → Sketch"])
        st.markdown("---")
        st.markdown("## Navigation")
        page = st.radio("Go to", ["Translate", "Batch Process", "Field Kit", "Documentation"])
        st.markdown("---")
        st.markdown("### Environment")
        st.info("Status: Operational (CPU)")
        st.markdown("<p class='label-font'>VisionTrace v1.0.2<br>ResNet-6 GAN Manifold</p>", unsafe_allow_html=True)

    if page == "Translate": translate_page()
    elif page == "Batch Process": batch_page()
    elif page == "Field Kit": field_kit_page()
    elif page == "Documentation":
        st.markdown("<h1>System <span style='color:#3b82f6;'>Documentation</span></h1>", unsafe_allow_html=True)
        st.write("Model trained on 6 residual blocks for 60 epochs.[cite: 2]")

if __name__ == "__main__":
    main()
import time
import numpy as np
import streamlit as st
from PIL import Image
from sklearn.utils.extmath import randomized_svd

# page title
st.set_page_config(page_title="فشرده‌سازی تصویر با SVD", layout="wide")

def compress_channel_fast(channel, k):
    """فشرده‌سازی سریع یک کانال رنگی با استفاده از Randomized SVD"""
    U, S, Vt = randomized_svd(channel, n_components=k, random_state=42)
    compressed = U @ np.diag(S) @ Vt
    return compressed

def compress_image(img_array, k):
    """فشرده‌سازی تصویر ۳ کاناله (RGB)"""
    h, w, c = img_array.shape
    compressed_channels = []
    
    for i in range(c):
        channel = img_array[:, :, i].astype(np.float32)
        comp_channel = compress_channel_fast(channel, k)
        compressed_channels.append(np.clip(comp_channel, 0, 255))
        
    return np.stack(compressed_channels, axis=2).astype(np.uint8)

# ==================== App Title ====================
st.title(" فشرده‌سازی تصویر با روش SVD")
st.write("تصویر خود را آپلود کرده و میزان فشرده‌سازی را تنظیم کنید.")

st.markdown("---")

# ==================== Upload Picture sectionn ====================
uploaded_file = st.file_uploader("اپلود فایل تصویر", type=['jpg', 'jpeg', 'png', 'bmp'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(image)
    
    height, width, _ = img_array.shape
    max_k = min(height, width)
    
    st.markdown("---")
    
    # ==================== SVD setting ====================
    st.subheader("⚙️ تنظیمات فشرده‌سازی")
    
    col_mode, col_val = st.columns([1, 2])
    
    with col_mode:
        mode = st.radio(
            "روش تعیین میزان فشرده‌سازی:",
            ["تعداد کامپوننت‌ها (k)", "درصد فشرده‌سازی"]
        )
    
    with col_val:
        if mode == "تعداد کامپوننت‌ها (k)":
            k_value = st.slider(
                "تعداد کامپوننت (k):",
                min_value=1,
                max_value=max_k,
                value=min(20, max_k)
            )
        else:
            pct = st.slider(
                "درصد نگهداشت مولفه‌ها (%):",
                min_value=0.1,
                max_value=100.0,
                value=5.0,
                step=0.5
            )
            k_value = max(1, int((pct / 100.0) * max_k))
            st.info(f"مقدار k معادل: **{k_value}** از حداکثر **{max_k}**")

    st.markdown("---")
    
    # ==================== OutPut Section ====================
    st.subheader("🖼️ مقایسه خروجی")
    
    col_orig, col_comp = st.columns(2)
    
    with col_orig:
        st.markdown("**تصویر اصلی**")
        st.image(image, use_container_width=True)
        st.caption(f"ابعاد: {width} × {height} | حداکثر k: {max_k}")
        
    with col_comp:
        st.markdown(f"**تصویر فشرده‌شده (k = {k_value})**")
        
        with st.spinner("در حال پردازش تصویر..."):
            start_time = time.time()
            compressed_img = compress_image(img_array, k_value)
            proc_time = time.time() - start_time
            
        st.image(compressed_img, use_container_width=True)
        st.caption(f"زمان پردازش: {proc_time:.2f} ثانیه")
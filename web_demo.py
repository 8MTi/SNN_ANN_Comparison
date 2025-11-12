# web_demo.py
import streamlit as st
import os
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="SNN vs ANN", layout="wide")
st.title("SNN vs ANN Comparison Toolkit")
st.sidebar.header("Select Result")

results = [f for f in os.listdir('results') if f.endswith('.npz')]
selected = st.sidebar.selectbox("Choose experiment", results)

if selected:
    data = np.load(f'results/{selected}', allow_pickle=True)
    ann_acc = data['ann_acc']
    snn_acc = data['snn_acc']
    ann_e = data['ann_energy'].item() / 1e3
    snn_e = data['snn_energy'].item() / 1e3

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        ax.plot(ann_acc, 'b-o', label='ANN')
        ax.plot(snn_acc, 'r-s', label='SNN')
        ax.set_title("Test Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy %")
        ax.legend()
        ax.grid()
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.bar(['ANN', 'SNN'], [ann_e, snn_e], color=['blue', 'orange'])
        ax.set_title("Energy per Sample")
        ax.set_ylabel("Energy (nJ)")
        st.pyplot(fig)

    st.success(f"Energy Saving: **{(1 - snn_e/ann_e)*100:.1f}%**")
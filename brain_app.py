import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Draw
import ollama
from PIL import Image
icon_image=Image.open("brain logo.png")
st.set_page_config(page_title="BBBDrug", page_icon=icon_image, layout="centered")
col1, col2=st.columns([1,5])
with col1:
    st.image(icon_image)
with col2:
    st.title("BBBDrug")
st.markdown("""
Predicts if a drug can cross the Blood Brain Barrier(BBB)
""")
st.write("*Powered by RDKit and DeepSeek AI*")
st.divider()

col1, col2=st.columns([3,1], vertical_alignment="bottom")
with col1:
    smiles_input = st.text_input("Enter Drug SMILES:", placeholder="Example: CC(=O)Oc1ccccc1C(=O)O for Aspirin")
with col2:
    st.write("")
    st.write("")
    run_btn = st.button("Analyse drug", type="primary")
if run_btn:
    if not smiles_input:
        st.warning("Please enter SMILES string")
    else:
        try:
            mol= Chem.MolFromSmiles(smiles_input)
            if not mol:
                st.error("Invalid SMILES!")
                st.stop()

            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            hbd = Descriptors.NumHDonors(mol)
            st.markdown("---")
            st.subheader("Physicochemical Profile")
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Weight (Da) (NMT <450)", f"{mw:.1f}")
            m_col2.metric("LogP (1.5 to 5.0)", f"{logp:.2f}")
            m_col3.metric("TPSA (Polarity) (NMT <90)", f"{tpsa:.1f}")
            m_col4.metric("H-Donors (NMT <3)", hbd)
            st.image(Draw.MolToImage(mol), caption="2D Chemical Structure", width=300)
            st.markdown("---")
            st.subheader("DeepSeek AI Analysis")
            prompt = f"""
            You are Senior Computational Biologist. Analyze this drug for CNS (Central Nervous System)
            The datas are:
            -Molecular Weight: {mw:.1f} (Rule: <450 preferred)
            -LogP: {logp:.2f} (Rule: 1.5 to 5.0 preferred)
            -TPSA: {tpsa:.1f} (Rule: <90 preferred)
            -H-Donor: {hbd:.1f} (Rule: <3 preferred)
        
            The Tasks for you are:
            1. Give a Verdict: Will it cross the BBB? (High/Medium/Low Probability)
            2. Explain why: Connect the data to the biology.
            3. Based on the data, predict whether it is a substrate for P-glycoprotein
            4. SUGGESTION: Suggest one chemical modification to improve it 
            5. Whether it can be used for CNS Disease treatments? (Yes/No)       
            Keep the answer scientific but concise (max 200 words).
            """
            with st.spinner("Connecting to DeepSeek AI..."):
                try:
                    response=ollama.chat(model='deepseek-r1:7b', messages=[{'role': 'user', 'content': prompt}])
                    st.success("*Analysis Generated Sucessfully*")
                    st.write(response['message']['content'])
                except Exception as e:
                    st.warning(f"AI Engine not detected. Ensure Ollama is running. Error: {e}")
                    st.info("You can use the PhysicoChemical Properties to interpret")
        except Exception as e:
            st.error(f"Critical Error: {e}")

st.markdown("---")
st.caption("Developed by Venkatesh R for learning to build BioInfo apps | Powered by RDKit, DeepSeek & StreamLit | Tutored by Gemini")
f_col1, f_col2 = st.columns([1, 20], vertical_alignment="bottom")
with f_col1:
    img = Image.open("brain logo.png")
    img_grey = img.convert("L")
    img_final = img_grey.convert("RGBA")
    img_final.putalpha(100)
    st.image(img_final, width=40)
with f_col2:
    st.markdown(
        '<span style="color: grey; font-size: 14px;">BBBDrug</span>',
        unsafe_allow_html=True
    )
st.markdown(
        '<span style="color: grey; font-size: 14px;">For the love of biology and computer</span>',
        unsafe_allow_html=True
    )
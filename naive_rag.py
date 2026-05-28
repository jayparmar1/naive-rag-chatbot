import numpy as np
import faiss
import os
import PyPDF2
from sentence_transformers import SentenceTransformer
from transformers import pipeline

def pdf_reader(file_path,chunk_size=300):
    pdf=PyPDF2.PdfReader(file_path)
    text=''
    for page in pdf.pages:
        text += page.extract_text()

    chunks=[text[ i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks


def setup_rag(chunks):
    embedder=SentenceTransformer('all-MiniLM-L6-v2')
    embeddings=embedder.encode(chunks,convert_to_tensor=True)
    dimension=len(embeddings[0])
    index=faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    model=pipeline('text2text-generation',model='google/flan-t5-base')
    return embedder, index, model

def retrieve(query,chunks,embedder,index,top_k=3):
    query_embeding=embedder.encode([query],convert_to_tensor=True)
    distances,indices=index.search(np.array(query_embeding),top_k)
    return [chunks[i] for i in indices[0]]


def answer_query(query,chunks,embedder,index,model):
    retrieve_chunks=retrieve(query,chunks,embedder,index)
    context='\n'.join(retrieve_chunks)
    prompt=f'question: {query}\n\nContext:{context}\n\n If the answer is not in the context, say "I dont know"Answer:'
    print(f'prompt: {prompt}')
    response=model(prompt,max_length=260)[0]['generated_text']
    return response.strip()


import streamlit as st

st.set_page_config(page_title='Naive RAG Chat',layout='centered')
st.title('Naive RAG Chat')
st.markdown('Ask questions about the employee handbook and get answers based on the content of the PDF.')

upload_file=st.file_uploader('upload your PDF file',type=['pdf'])


if upload_file is not None:
    with st.spinner('Processing your pDF file'):
        chunks=pdf_reader(upload_file,chunk_size=300)
        embedder, index, model=setup_rag(chunks)

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history=[]

    with st.form(key='chat_form'):
        user_input=st.text_input('Ask a question about the employee handbook',placeholder='e.g. what is leave policy')
        submit_button=st.form_submit_button('ask')

    if submit_button and user_input:
        response=answer_query(user_input,chunks,embedder,index,model)
        st.session_state.chat_history.append(('You', user_input))
        st.session_state.chat_history.append(('bot', response))

    for speaker, msg in st.session_state.chat_history:
        if speaker== 'You':
            st.markdown(f"🧑 **{speaker}**: {msg}")
        else:
            st.markdown(f"🤖 **{speaker}**: {msg}")


else: 
    st.info('Please upload a PDF file to start chatting.')
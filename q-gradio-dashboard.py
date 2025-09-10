import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
from transformers import pipeline
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import gradio as gr
from dotenv import load_dotenv

load_dotenv()
# Load dataset
questions_df = pd.read_csv(
    "questions_with_predicted_answers.csv", encoding = 'utf-8')

# Build vector database from questions
raw_documents = TextLoader(
    r"C:\Users\hp\PycharmProjects\LLM-Project\question-answer-system\questions_with_predicted_answers.csv").load()
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50, separator="\n")
documents = text_splitter.split_documents(raw_documents)

db_questions = Chroma.from_documents(documents, OpenAIEmbeddings())
retriever = db_questions.as_retriever(search_kwargs={"k": 5})

# Initialize QA pipeline
question_answerer = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")


# Function to retrieve context automatically and answer
def answer_question(user_question):
    # Retrieve top 5 relevant documents
    docs = retriever.get_relevant_documents(user_question)
    combined_context = " ".join([doc.page_content for doc in docs])

    # Generate answer using Hugging Face QA model
    if combined_context.strip() == "":
        return "No relevant context found in the dataset."

    result = question_answerer(question=user_question, context=combined_context)
    return result["answer"]


# Gradio dashboard
with gr.Blocks(theme=gr.themes.Glass()) as dashboard:
    gr.Markdown("# LLM Question Answering System")

    with gr.Row():
        user_query = gr.Textbox(label="Enter your question", placeholder="e.g. When did Ghana gain independence?")

    submit_button = gr.Button("Get Answer")
    output = gr.Textbox(label="Predicted Answer")

    submit_button.click(fn=answer_question, inputs=[user_query], outputs=[output])

if __name__ == "__main__":
    dashboard.launch()

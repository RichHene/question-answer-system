# Question Answering System with Hugging Face and Gradio

![Alt text](/data/Capture.PNG)

This project implements a question answering (QA) system powered by a Hugging Face transformer model. The system is trained on the [Question Answering Dataset by rtatman](https://www.kaggle.com/rtatman/questionanswer-dataset) and provides a user-friendly interface via Gradio, allowing users to ask questions and receive answers instantly.

---

## Project Motivation

The goal of this project is to build an intelligent system capable of understanding questions and providing accurate answers. It combines data cleaning, exploration, classification, and question answering techniques, and demonstrates the use of vector embeddings for semantic retrieval.

---

## Workflow

### 1. Data Collection

- Downloaded multiple question-answer files (`S08`, `S09`, `S10`) from the Kaggle dataset.
- Concatenated them into a single dataframe for ease of processing.

### 2. Data Cleaning & Preprocessing

- Identified missing values in columns: `Question`, `Answer`, `DifficultyFromQuestioner`, `DifficultyFromAnswerer`.
- Filled missing difficulty levels with `'medium'` or copied from the other column when available.
- Dropped rows missing `Question` or `Answer`.
- Removed unnecessary columns such as `ArticleFile`.
- Exported the cleaned dataset as `q_and_a.csv`.

### 3. Exploratory Data Analysis

- Explored distributions of difficulty levels and answer diversity.
- Visualized missing data using heatmaps to understand gaps.
- Examined column statistics to ensure data consistency.

### 4. Question Classification

- Used a zero-shot classification pipeline (facebook/bart-large-mnli) to categorize questions into difficulty levels: easy, medium, hard, too easy, too hard
- Post-processed predictions to assign the label with the highest probability.

### 5. Question Answering Model

- Implemented a Hugging Face QA pipeline (distilbert-base-uncased-distilled-squad) to answer questions.
- Added predicted answers to the dataset under a new column PredictedAnswer.

### 6. Semantic Search with Vector Embeddings

- Converted all questions into embeddings using OpenAIEmbeddings
- Stored embeddings in a Chroma vector database.
- Split questions into chunks for better retrieval using CharacterTextSplitter.

### 7. Gradio Dashboard

- Developed a dashboard where users can type a question and receive answers.
- Integrated vector search to retrieve the most relevant context automatically.
- Displayed answers in a clean, interactive interface.

### 8. Future Work

- Plan to revisit this project to improve accuracy of the QA system.
- As data science skills increase, I will integrate larger datasets, more advanced models, and better evaluation metrics to enhance reliability and robustness.

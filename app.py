import os
from langchain_community.document_loaders import JSONLoader
from langchain_community.vectorstores import Chroma
from langchain_nomic import NomicEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

def main():
    """
    Main function to set up and run the RAG pipeline.
    """
    # 1. Load the JSON file
    # The data.json file is in the same directory.
    file_path = './data.json'
    
    # The jq_schema extracts all fields from each JSON object.
    loader = JSONLoader(
        file_path=file_path,
        jq_schema='.[] | to_entries | map("\(.key): \(.value|tostring)") | join(", ")',
        text_content=True
    )
    documents = loader.load()
    print("Loaded documents from data.json")

    # 2. Create embeddings using nomic-embed-text
    print("Creating embeddings with nomic-embed-text...")
    embeddings = NomicEmbeddings(model="nomic-embed-text")

    # 3. Create Chroma vector store from the documents
    print("Creating Chroma vector store...")
    vectorstore = Chroma.from_documents(documents, embeddings)

    # 4. Set up the LLM using llama3.2:3b model from Ollama
    llm = Ollama(model="llama3.2:3b")
    print("Initialized Ollama with model llama3.2:3b")

    # 5. Create the RAG chain with a custom prompt
    prompt_template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

    {context}

    Question: {question}
    Answer:"""
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        chain_type_kwargs={"prompt": PROMPT}
    )
    print("RAG chain created.")

    # 6. Start a loop to ask questions
    print("\nEnter your questions. Type 'exit' to quit.")
    while True:
        query = input("\nQuestion: ")
        if query.lower() == 'exit':
            break
        if query:
            try:
                result = qa_chain.invoke({"query": query})
                print("Answer:", result['result'])
            except Exception as e:
                print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()

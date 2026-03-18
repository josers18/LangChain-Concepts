# Langchain

- Made up of a larger ecosystem
  - LangSmith - deploying apps in production
  - LangGraph - creating AI agents

Components
- LLM
- Decision Mechanism
- Database
- Retrieval

```Python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)

llm.invoke('What is LangChain?')


from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Llama-3.2-3B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens":100}
)

llm.invoke('What is Hugging Face?')

```

## Prompt Templates

- Recipes - for defining prompts for LLMs
- Can contain instructions, examples, and additional context

```Python
from langchain_core.prompts import PromptTemplate

template = "Explain this concept simply and concisely: {concept}"
prompt_template = PromptTemplate.from_template(
    template=template
)
prompt = prompt_template.invoke({"concept":"Prompt LLMs"})
print(prompts)

```
## Integration with an LLM Chain

```Python
llm = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Llama-3.2-3B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens":100}
)
llm_chain = prompt_teplate | llm
# Langchain expression language LCEL pipe | Operator, Chains connect calls to different Components

concept = "Prompting LLMs"
print(llm_chain.invoke({"concept":concept}))

```

## Chat Models

```Python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant that translates {input_language} to {output_language}."),
    ("user","Translate this text: {text_to_translate}")
])

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)

llm_chain = template | llm
math = 'What is five times five'

response = llm_chain.invoke({"math": math})
print(response.content)

```

## Few Shot Prompting

```Python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

example_prompt = PromptTemplate.from_template("Question:{question}nAnswer:{answer}")

prompt = example_prompt.invoke({
    "question":"What is LangChain?",
    "answer":"LangChain is a framework for building applications with large language models (LLMs)."
})

print(prompt.text)
```

```Python
prompt_template = FewShotPromptTemplate(
    examples=[
        {"question":"What is LangChain?","answer":"LangChain is a framework for building applications with large language models (LLMs)."},
        {"question":"What is Hugging Face?","answer":"Hugging Face is a company that provides tools and models for natural language processing."}
    ],
    example_prompt=example_prompt,
    prefix="Answer the following questions based on the examples provided.",
    suffix="Question:{question}nAnswer:",
    input_variables=["question"]
)

#Invoke it

prompt = prompt_template.invoke({
    "question":"What is OpenAI?"
})
print(prompt.text)

#Integration in a chain

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)

llm_chain = prompt_template | llm
response = llm_chain.invoke({
    "question":"What is OpenAI?"
})
print(response.content)

```
## Sequential Chains

```Python
destination_prompt = PromptTemplate(
    input_variables=["destination"],
    template="I am planning a trip to {destination}, Can you suggest some activities to do there?"
)

activities_prompt = PromptTemplate(
    input_variables=["activities"],
    template="Here are some activities: {activities}. Which one is the most popular?"
)

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)

seq_chain = ({activities: destination_prompt | llm | StrOutputParser()}
    | activities_prompt | llm | StrOutputParser())

print(seq_chain.invoke({"destination":"Paris"}))
```
## LangChain Agents

- ReAct agents - reason and act
- LangGraph, a branch of LangChain centered around designing agent systems
- Unified, tool-agnostic syntax

```Python
from langgraph.prebuilt import create_react_agent
from langchain_community.agent_toolkits.load_tools import load_tools

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)

tools = load_tools(
    ["serpapi","llm-math"],
    llm=llm
)
agent = create_react_agent(
    llm=llm,
    tools=tools
)

messages = agent.invoke(
    {"input":"What is the capital of France? What is 15% of 200?"}
)
print(messages)
print(messages[-1].content)
```

## Tool Formats

```Python
from langchain_community.agent_toolkits.load_tools import load_tools
tools = load_tools(
    ["serpapi","llm-math"],
    llm=llm
)

tools = load_tools(
    ["wikipedia","llm-math"],
    llm=llm
)

print(tools[0].name)

print(tools[0].description)

print(tools[0].return_direct)

#Turning functions into tools

from langchain_core.tools import tool

@tool
def financial_report(company: str, revenue: int, expenses: int) -> str:
    profit = revenue - expenses
    return f"The financial report for {company} shows a profit of ${profit}."


from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model='gpt-4o-mini',
    api_key='...'
)
agent = create_react_agent(
    llm=llm,
    tools=[financial_report]
)

messages = agent.invoke(
    {"input":[("human","Generate a financial report for 'TechCorp' with a revenue of 1,000,000 and expenses of 750,000.")]}
)
print(messages)
print(messages[-1].content)
```

## Retrieval Augmented Generation (RAG)

- Document Loaders are classes designed to load and configure documents for system integration

### PDF Loader
```Python
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("sample.pdf")
data = loader.load()
print(data[0].page_content)
```
### CSV Loader
```Python
from langchain_community.document_loaders.csv_loader import CSVLoader
loader = CSVLoader(file_path="sample.csv")
data = loader.load()
print(data[0].page_content)
```

### Html Loader
```Python
from langchain_community.document_loaders import UnstructuredHTMLLoader
loader = UnstructuredHTMLLoader("sample.html")
data = loader.load()
print(data[0].page_content)
```
## Splitting Data for Retrieval
```Python
from langchain_text_splitters import CharacterTextSplitter

ct_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len
)

docs = ct_splitter.split_text(data)
print(docs)
print([len(d) for d in docs])

#Recursive Character Text splitter

from lanchain_text_splitters import RecursiveCharacterTextSplitter

rc_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n","\n"," ",""],
    chunk_size=1000,
    chunk_overlap=200
)

docs = rc_splitter.split_text(data)
print(docs)

```
separators=["\n\n","\n"," ",""],
1. Try splitting by paragraph: "\n\n"
2. Try splitting by sentence: "\n"
3. Try splitting by words: " "

```Python
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = UnstructuredHTMLLoader("sample.html")
data = loader.load()
rc_splitter = RecursiveCharacterTextSplitter(
    separators=["."],
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

docs = rc_splitter.split_documents(data)
print(docs[0ß])
```

## RAG Storage and Retrieval Using Vector Databases

```Python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embedding_function = OpenAIEmbeddings(
    model='text-embedding-3-small',
    api_key='...'
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_function,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":2}
)

#Chaining it all together

from langchain_core.runnables import RunnablePassthrough

rag_chain = ({"guidelines": retriever, "copy": RunnablePassthrough()}
    | prompt_template | llm | StrOutputParser())

response = rag_chain.invoke({
    "copy":"Summarize the guidelines for using LangChain."
})

print(response.content)

```

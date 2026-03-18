![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Topics](https://img.shields.io/badge/Topics-14-blueviolet?style=flat-square)

A comprehensive reference for building LLM applications with LangChain — prompt templates, LCEL chains, agents, tools, RAG pipelines, and vector store integration.

---

## Table of Contents

1. [LangChain Ecosystem Overview](#1-langchain-ecosystem-overview)
2. [Installation](#2-installation)
3. [LLM Setup](#3-llm-setup)
4. [Prompt Templates](#4-prompt-templates)
5. [LangChain Expression Language (LCEL) and Chains](#5-langchain-expression-language-lcel-and-chains)
6. [Chat Models and ChatPromptTemplate](#6-chat-models-and-chatprompttemplate)
7. [Few-Shot Prompting](#7-few-shot-prompting)
8. [Sequential Chains](#8-sequential-chains)
9. [Output Parsers](#9-output-parsers)
10. [Memory and Conversation History](#10-memory-and-conversation-history)
11. [LangChain Agents and LangGraph ReAct](#11-langchain-agents-and-langgraph-react)
12. [Tools](#12-tools)
13. [Retrieval Augmented Generation (RAG)](#13-retrieval-augmented-generation-rag)
14. [Document Loaders](#14-document-loaders)
15. [Text Splitting](#15-text-splitting)
16. [RAG Storage and Retrieval with Vector Databases](#16-rag-storage-and-retrieval-with-vector-databases)
17. [Quick Reference Cheat Sheet](#17-quick-reference-cheat-sheet)

---

## 1. LangChain Ecosystem Overview

LangChain is an open-source framework for building applications powered by large language models (LLMs). It provides composable abstractions for connecting LLMs with external data sources, tools, memory, and multi-step reasoning logic. Rather than writing brittle prompt strings and manual API calls, LangChain lets you declare pipelines as composable components that can be swapped, extended, and observed.

The LangChain ecosystem consists of three closely related projects:

**LangChain** is the core library. It provides the building blocks — prompt templates, chains, output parsers, retrievers, and document loaders — that you assemble into LLM-powered applications.

**LangSmith** is an observability and evaluation platform. It traces every step of a LangChain pipeline, records inputs and outputs, and enables you to run automated evaluations and A/B tests before deploying to production.

**LangGraph** is a stateful, graph-based orchestration layer built on top of LangChain. It models multi-agent workflows as directed graphs where nodes are callables (tools, LLMs, or arbitrary Python functions) and edges encode conditional control flow. It is the recommended approach for building agents.

### Four Core Components

| Component | Role |
|---|---|
| LLM / Chat Model | Generates text from a prompt |
| Prompt Template | Structures input into a well-formed prompt |
| Chain | Connects components into a pipeline using the `\|` operator |
| Retriever | Fetches relevant documents from a vector store or knowledge base |

> **When to use:** Start with LangChain whenever you need to move beyond a single `llm.invoke()` call — combining prompts, conditional logic, external data, or multi-step reasoning. Add LangSmith when you need visibility into production pipelines. Add LangGraph when your workflow requires branching, looping, or multiple cooperating agents.

---

## 2. Installation

Install the core LangChain packages along with provider integrations and supporting libraries using pip. Each package corresponds to a specific integration or capability.

```bash
pip install langchain langchain-openai langchain-huggingface langchain-community langchain-chroma langchain-text-splitters langgraph
```

- `langchain` — core framework and abstractions
- `langchain-openai` — OpenAI and Azure OpenAI integrations
- `langchain-huggingface` — HuggingFace pipeline and embeddings integrations
- `langchain-community` — community-maintained loaders, tools, and retrievers
- `langchain-chroma` — Chroma vector store integration
- `langchain-text-splitters` — document chunking utilities
- `langgraph` — stateful agent orchestration

---

## 3. LLM Setup

LangChain provides a unified interface for interacting with different LLM providers. Regardless of which provider you use, the same `.invoke()`, `.stream()`, and `.batch()` methods apply, making it straightforward to swap models without rewriting pipeline logic.

Always load API keys from environment variables rather than hardcoding them in source files. Use `python-dotenv` to load a `.env` file during development, and rely on your deployment environment's secret manager in production.

```python
import os
from dotenv import load_dotenv

load_dotenv()  # loads OPENAI_API_KEY from a .env file
```

### OpenAI (ChatOpenAI)

`ChatOpenAI` wraps OpenAI's chat completion API. It accepts a `model` name and reads the API key from the environment.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Single synchronous call
response = llm.invoke("What is LangChain?")
print(response.content)
```

### Streaming Responses

Use `.stream()` when you want to display tokens as they are generated rather than waiting for the full response.

```python
for chunk in llm.stream("Explain retrieval augmented generation in three sentences."):
    print(chunk.content, end="", flush=True)
```

### HuggingFace (HuggingFacePipeline)

`HuggingFacePipeline` runs a model locally using the HuggingFace `transformers` library. This is useful for offline use, cost control, or running open-weight models.

```python
from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Llama-3.2-3B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 100}
)

response = llm.invoke("What is Hugging Face?")
print(response)
```

> **When to use:** Use `ChatOpenAI` when you need the best available model quality or are already in the OpenAI ecosystem. Use `HuggingFacePipeline` when you need local inference, data privacy, or want to run fine-tuned open-weight models without external API calls.

---

## 4. Prompt Templates

Prompt templates are parameterized string recipes. Instead of constructing prompts by hand with f-strings, templates define the structure of a prompt once and let you fill in variable slots at call time. This separation keeps your prompts maintainable, testable, and reusable across different LLMs.

### PromptTemplate.from_template

`PromptTemplate.from_template()` is the simplest way to create a template. It infers the input variables automatically from `{placeholder}` syntax.

```python
from langchain_core.prompts import PromptTemplate

template = "Explain this concept simply and concisely: {concept}"
prompt_template = PromptTemplate.from_template(template=template)

prompt = prompt_template.invoke({"concept": "Prompt LLMs"})
print(prompt)
```

The `.invoke()` method returns a `StringPromptValue` object. Passing it directly to an LLM or a chain works seamlessly because LangChain's runnable protocol handles the conversion automatically.

### Input Variables

You can declare input variables explicitly, which is useful for documentation and validation:

```python
from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate(
    input_variables=["topic", "audience"],
    template="Write a {audience}-friendly explanation of {topic}."
)

prompt = prompt_template.invoke({"topic": "neural networks", "audience": "beginner"})
print(prompt.text)
```

### ChatPromptTemplate

`ChatPromptTemplate.from_messages()` structures a prompt as a list of role-tagged messages (system, human, ai). This maps directly to the chat completion API format and is the correct template type to use with chat models.

```python
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert software engineer who explains concepts clearly."),
    ("user", "Explain {concept} with a short code example.")
])

prompt = chat_template.invoke({"concept": "dependency injection"})
print(prompt)
```

> **When to use:** Use `PromptTemplate` for completion-style models or simple string prompts. Use `ChatPromptTemplate` whenever you work with chat models (GPT-4, Claude, Llama-3-Instruct) because it preserves the role structure the model was fine-tuned on, leading to better instruction following.

---

## 5. LangChain Expression Language (LCEL) and Chains

LangChain Expression Language (LCEL) is a declarative syntax for composing LangChain components into pipelines. The core operator is `|` (pipe), which connects the output of one component to the input of the next — the same concept as Unix shell pipes.

A typical chain looks like:

```
prompt_template | llm | output_parser
```

Each component in an LCEL chain must implement the `Runnable` protocol, which guarantees `.invoke()`, `.stream()`, and `.batch()` are available on the composed chain automatically.

### Basic Chain with StrOutputParser

`StrOutputParser` extracts the string content from an LLM's response object, so the final output of the chain is a plain Python string rather than a `BaseMessage`.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

prompt_template = PromptTemplate.from_template(
    "Explain this concept simply and concisely: {concept}"
)

chain = prompt_template | llm | StrOutputParser()

concept = "Prompting LLMs"
print(chain.invoke({"concept": concept}))
```

### RunnablePassthrough

`RunnablePassthrough` passes its input through to the next component unchanged. It is commonly used inside a dictionary to merge the original user input with retriever results.

```python
from langchain_core.runnables import RunnablePassthrough

# Passes the "question" key through while the retriever handles "context"
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)
```

> **When to use:** Use LCEL whenever you build multi-step pipelines. Its lazy evaluation, streaming support, and automatic `.batch()` parallelism make it far more capable than manually calling `.invoke()` on each component in sequence.

---

## 6. Chat Models and ChatPromptTemplate

Chat models expect a list of messages rather than a single string. `ChatPromptTemplate` structures the prompt in that format, letting you define system instructions, conversation history, and the current user turn as distinct roles.

The following example builds a translation chain. The system message establishes the assistant's role, and the user message provides the text to translate. The invoke call must pass all variables declared in the template — `input_language`, `output_language`, and `text_to_translate`.

```python
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("user", "Translate this text: {text_to_translate}")
])

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

llm_chain = template | llm | StrOutputParser()

response = llm_chain.invoke({
    "input_language": "English",
    "output_language": "French",
    "text_to_translate": "Hello, how are you?"
})
print(response)
```

The `StrOutputParser` at the end of the chain means `response` is already a plain string. You do not need `.content` on the result.

---

## 7. Few-Shot Prompting

Few-shot prompting improves LLM output quality by including example question-answer pairs in the prompt. The model generalizes from those examples when answering the actual question.

LangChain's `FewShotPromptTemplate` automates the formatting of examples into a consistent structure. You define an `example_prompt` that controls how each example is rendered, provide a list of example dicts, and set a `prefix` (instructions before the examples) and a `suffix` (the slot for the real question).

### Formatting Individual Examples

Each example is formatted using a `PromptTemplate`. The template string uses `\n` (a literal newline escape) to separate the question from the answer on distinct lines.

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

example_prompt = PromptTemplate.from_template(
    "Question: {question}\nAnswer: {answer}"
)

prompt = example_prompt.invoke({
    "question": "What is LangChain?",
    "answer": "LangChain is a framework for building applications with large language models (LLMs)."
})

print(prompt.text)
```

### Building the Full Few-Shot Prompt

`FewShotPromptTemplate` assembles the prefix, all formatted examples, and the suffix into a single prompt string. The suffix also uses `\n` to place the answer on a new line, prompting the model to continue from there.

```python
prompt_template = FewShotPromptTemplate(
    examples=[
        {
            "question": "What is LangChain?",
            "answer": "LangChain is a framework for building applications with large language models (LLMs)."
        },
        {
            "question": "What is Hugging Face?",
            "answer": "Hugging Face is a company that provides tools and models for natural language processing."
        }
    ],
    example_prompt=example_prompt,
    prefix="Answer the following questions based on the examples provided.",
    suffix="Question: {question}\nAnswer:",
    input_variables=["question"]
)

# Invoke the template directly
prompt = prompt_template.invoke({"question": "What is OpenAI?"})
print(prompt.text)
```

### Integrating Few-Shot Prompting in a Chain

Once the `FewShotPromptTemplate` is defined, it slots directly into an LCEL chain like any other prompt template.

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

llm_chain = prompt_template | llm | StrOutputParser()

response = llm_chain.invoke({"question": "What is OpenAI?"})
print(response)
```

> **When to use:** Use few-shot prompting when zero-shot instructions do not produce the format or style you need. Providing two to five concrete examples dramatically improves consistency, especially for classification, extraction, or structured output tasks.

---

## 8. Sequential Chains

Sequential chains pass the output of one sub-chain as an input to the next. In LCEL, you accomplish this by placing a dictionary at the head of the chain that maps named keys to sub-chains. Each sub-chain runs in parallel, and their outputs are merged into a single dict that is forwarded to the next component.

The key names in the dictionary must be quoted strings. They correspond directly to the `input_variables` of the downstream prompt.

```python
import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

destination_prompt = PromptTemplate(
    input_variables=["destination"],
    template="I am planning a trip to {destination}. Can you suggest some activities to do there?"
)

activities_prompt = PromptTemplate(
    input_variables=["activities"],
    template="Here are some activities: {activities}. Which one is the most popular?"
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

seq_chain = (
    {"activities": destination_prompt | llm | StrOutputParser()}
    | activities_prompt | llm | StrOutputParser()
)

print(seq_chain.invoke({"destination": "Paris"}))
```

In this example, the first sub-chain generates a list of activities for Paris and stores the result under the key `"activities"`. The `activities_prompt` then consumes that value to ask which activity is most popular. The two LLM calls happen in the same invocation with no additional orchestration code.

---

## 9. Output Parsers

Output parsers transform the raw text returned by an LLM into a structured Python object. Choosing the right parser lets you enforce output format without manually parsing strings.

### StrOutputParser

`StrOutputParser` is the simplest parser. It extracts the string content from an LLM message object and returns a plain Python `str`.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import os

chain = (
    PromptTemplate.from_template("Name three colors: {theme}")
    | ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    | StrOutputParser()
)

result = chain.invoke({"theme": "ocean"})
print(type(result))   # <class 'str'>
print(result)
```

### JsonOutputParser

`JsonOutputParser` instructs the LLM to return a JSON object and then parses the response into a Python dictionary. It handles markdown code fences automatically.

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import os

parser = JsonOutputParser()

chain = (
    PromptTemplate.from_template(
        "Return a JSON object with keys 'name' and 'capital' for the country: {country}.\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    | ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    | parser
)

result = chain.invoke({"country": "Japan"})
print(result["name"])     # Japan
print(result["capital"])  # Tokyo
```

### PydanticOutputParser

`PydanticOutputParser` validates the LLM's JSON output against a Pydantic model, raising a validation error if the structure or types do not match.

```python
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import os

class Country(BaseModel):
    name: str = Field(description="The country name")
    capital: str = Field(description="The capital city")
    population: int = Field(description="Approximate population")

parser = PydanticOutputParser(pydantic_object=Country)

chain = (
    PromptTemplate.from_template(
        "Provide information about {country}.\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    | ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    | parser
)

result = chain.invoke({"country": "Brazil"})
print(result.name)        # Brazil
print(result.capital)     # Brasília
print(result.population)  # integer
```

> **When to use:** Use `StrOutputParser` for conversational or free-form text. Use `JsonOutputParser` when downstream code needs a dictionary. Use `PydanticOutputParser` when you need strict type validation and want IDE autocomplete on the result.

---

## 10. Memory and Conversation History

By default, each call to an LLM is stateless — the model has no recollection of previous turns. Memory components solve this by accumulating conversation history and injecting it into each new prompt.

### ConversationBufferMemory

`ConversationBufferMemory` stores every message in full. It is the simplest option and works well for short conversations.

```python
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

memory = ConversationBufferMemory(return_messages=True)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

chain = prompt | llm | StrOutputParser()

def chat(user_input: str) -> str:
    history = memory.load_memory_variables({})["history"]
    response = chain.invoke({"input": user_input, "history": history})
    memory.save_context({"input": user_input}, {"output": response})
    return response

print(chat("My name is Alex."))
print(chat("What is my name?"))  # The model remembers "Alex"
```

### ConversationSummaryMemory

`ConversationSummaryMemory` uses an LLM to compress older turns into a running summary. This keeps the context window manageable for long conversations.

```python
from langchain.memory import ConversationSummaryMemory
from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

summary_memory = ConversationSummaryMemory(llm=llm, return_messages=True)

summary_memory.save_context(
    {"input": "Tell me about the French Revolution."},
    {"output": "The French Revolution began in 1789 and fundamentally transformed French society..."}
)

# The memory summarizes older exchanges, preventing unbounded context growth
print(summary_memory.load_memory_variables({}))
```

> **When to use:** Use `ConversationBufferMemory` for short sessions where full fidelity matters (customer support, code review). Use `ConversationSummaryMemory` for long sessions where token cost or context length is a concern (research assistants, tutoring).

---

## 11. LangChain Agents and LangGraph ReAct

An agent is an LLM that can choose which actions to take in order to answer a question. Rather than following a fixed pipeline, the agent observes the result of each action and decides what to do next. This loop continues until the agent determines it has enough information to produce a final answer.

### The ReAct Pattern

ReAct (Reason + Act) is the most common agent pattern. At each step the model:

1. **Reasons** about the current state and what information is still needed.
2. **Acts** by selecting a tool and providing arguments.
3. **Observes** the tool's output.
4. Repeats until it can give a final answer.

LangGraph's `create_react_agent` builds this loop as a directed graph. The function returns a compiled LangGraph application that exposes the same `.invoke()` interface as any other LangChain component.

### Creating a ReAct Agent

The agent accepts messages using LangGraph's standard message format: a `"messages"` key containing a list of `(role, content)` tuples.

```python
import os
from langchain_openai import ChatOpenAI
from langchain_community.agent_toolkits.load_tools import load_tools
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

tools = load_tools(
    ["serpapi", "llm-math"],
    llm=llm
)

agent = create_react_agent(
    llm=llm,
    tools=tools
)

# Invoke using the LangGraph message format
result = agent.invoke(
    {"messages": [("human", "What is the capital of France? What is 15% of 200?")]}
)

print(result)
# LangGraph returns {"messages": [...]}, so index into that key
print(result["messages"][-1].content)
```

> **When to use:** Use agents when the set of steps needed to answer a question cannot be determined in advance — for example, multi-hop research, calculator use, or database queries. Use a fixed LCEL chain when the steps are known and deterministic, because agents are slower and less predictable than chains.

---

## 12. Tools

Tools are Python functions that an agent can call. LangChain ships with many built-in tools and provides a `@tool` decorator to turn any Python function into an agent-compatible tool.

### Built-in Tools with load_tools

`load_tools` returns a list of pre-built tools by name. Some tools (like `llm-math`) require an LLM to function and accept one as a parameter.

```python
import os
from langchain_openai import ChatOpenAI
from langchain_community.agent_toolkits.load_tools import load_tools

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Load search and math tools
tools = load_tools(["serpapi", "llm-math"], llm=llm)

# Load Wikipedia and math tools
tools = load_tools(["wikipedia", "llm-math"], llm=llm)

# Inspect tool metadata
print(tools[0].name)           # Tool name used by the agent
print(tools[0].description)    # Description the LLM reads to decide when to use the tool
print(tools[0].return_direct)  # If True, the tool's output is returned directly without further LLM processing
```

### Custom Tools with the @tool Decorator

Any Python function decorated with `@tool` becomes an agent-compatible tool. The function's docstring is used as the tool's description, so write it clearly — the agent reads it to decide whether to invoke the tool.

```python
from langchain_core.tools import tool

@tool
def financial_report(company: str, revenue: int, expenses: int) -> str:
    """Generate a financial report for a company given its revenue and expenses."""
    profit = revenue - expenses
    return f"The financial report for {company} shows a profit of ${profit}."
```

### Using a Custom Tool in an Agent

Pass custom tools to `create_react_agent` the same way as built-in tools.

```python
import os
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

agent = create_react_agent(
    llm=llm,
    tools=[financial_report]
)

result = agent.invoke(
    {"messages": [("human", "Generate a financial report for 'TechCorp' with a revenue of 1,000,000 and expenses of 750,000.")]}
)

print(result)
print(result["messages"][-1].content)
```

> **When to use:** Use `load_tools` for rapid prototyping with standard capabilities (search, math, Wikipedia). Use `@tool` to expose your own business logic — database queries, internal APIs, calculations — to the agent.

---

## 13. Retrieval Augmented Generation (RAG)

Retrieval Augmented Generation (RAG) is a pattern that grounds an LLM's responses in your own documents. Without RAG, an LLM can only draw on its training data, which has a knowledge cutoff and does not include private or proprietary information. RAG solves this by retrieving relevant document chunks at query time and injecting them into the prompt as context.

The four-step RAG pipeline:

1. **Load** — ingest documents from PDFs, websites, databases, or other sources.
2. **Split** — chunk documents into pieces small enough to fit in an embedding model's context window.
3. **Embed** — convert each chunk into a dense vector representation using an embedding model.
4. **Retrieve** — at query time, embed the user's question and find the most similar document chunks using vector similarity search.

> **When to use:** Use RAG whenever you need an LLM to answer questions about documents it was not trained on — internal wikis, product documentation, research papers, legal contracts, or any domain-specific knowledge base.

---

## 14. Document Loaders

Document loaders are classes that read data from external sources and return a list of `Document` objects. Each `Document` has two attributes:

- `.page_content` — the raw text of the chunk
- `.metadata` — a dictionary of source information (file path, page number, URL, etc.)

LangChain provides loaders for hundreds of source types through `langchain-community`.

### PDF Loader

`PyPDFLoader` reads a PDF file and returns one `Document` per page.

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("sample.pdf")
data = loader.load()
print(data[0].page_content)  # Text from the first page
print(data[0].metadata)      # {"source": "sample.pdf", "page": 0}
```

### CSV Loader

`CSVLoader` reads a CSV file and returns one `Document` per row. Each document's `page_content` is a key-value representation of the row.

```python
from langchain_community.document_loaders.csv_loader import CSVLoader

loader = CSVLoader(file_path="sample.csv")
data = loader.load()
print(data[0].page_content)
```

### HTML Loader

`UnstructuredHTMLLoader` strips HTML tags and extracts the visible text from an HTML file.

```python
from langchain_community.document_loaders import UnstructuredHTMLLoader

loader = UnstructuredHTMLLoader("sample.html")
data = loader.load()
print(data[0].page_content)
```

### Text Loader

`TextLoader` reads a plain text file as a single `Document`.

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("notes.txt", encoding="utf-8")
data = loader.load()
print(data[0].page_content)
```

### Web Loader

`WebBaseLoader` fetches a web page and extracts its visible text content.

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://docs.langchain.com/docs/")
data = loader.load()
print(data[0].page_content[:500])
```

> **When to use:** Choose the loader that matches your source type. Prefer `PyPDFLoader` for academic papers and reports, `CSVLoader` for tabular data, `WebBaseLoader` for live web content, and `TextLoader` for pre-processed plain text files.

---

## 15. Text Splitting

Embedding models and LLMs have fixed context window limits. A full document is usually too large to embed or pass as context in a single call. Text splitters break documents into smaller, overlapping chunks so that each chunk fits within those limits while preserving enough local context to be semantically meaningful.

Two parameters control chunking behavior for all splitters:

- `chunk_size` — the maximum number of characters (or tokens) in a single chunk.
- `chunk_overlap` — the number of characters shared between adjacent chunks. Overlap prevents a sentence from being cut across a chunk boundary and losing context.

### CharacterTextSplitter

`CharacterTextSplitter` splits on a single separator character. It is fast and predictable, making it a good default for structured text with consistent line breaks.

```python
from langchain_text_splitters import CharacterTextSplitter

chunk_size = 500
chunk_overlap = 50

ct_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len
)

docs = ct_splitter.split_text(data)
print(docs)
print([len(d) for d in docs])
```

### RecursiveCharacterTextSplitter

`RecursiveCharacterTextSplitter` is the recommended general-purpose splitter. It tries a list of separators in order, falling back to the next one only when a chunk still exceeds `chunk_size`. This produces more natural splits that respect paragraph and sentence boundaries.

The default separator hierarchy is: double newline (`\n\n`) to split by paragraph first, then single newline (`\n`) to split by line, then space (` `) to split by word, and finally empty string (`""`) to split by character as a last resort.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

rc_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=200
)

docs = rc_splitter.split_text(data)
print(docs)
```

### split_text vs split_documents

Use `split_text()` when you have a raw string. Use `split_documents()` when you have a list of `Document` objects returned by a loader — it preserves the `.metadata` from each document.

```python
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = UnstructuredHTMLLoader("sample.html")
data = loader.load()

chunk_size = 500
chunk_overlap = 50

rc_splitter = RecursiveCharacterTextSplitter(
    separators=["."],
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

docs = rc_splitter.split_documents(data)
print(docs[0])
```

> **When to use:** Use `CharacterTextSplitter` for uniform, predictable text (logs, source code). Use `RecursiveCharacterTextSplitter` for natural language prose — it almost always produces better semantic chunks than a single-separator approach.

---

## 16. RAG Storage and Retrieval with Vector Databases

After splitting documents into chunks, you embed each chunk using an embedding model and store the resulting vectors in a vector database. At query time, the user's question is embedded with the same model and the database returns the most similar chunks by cosine similarity or dot product.

### Creating Embeddings and a Vector Store

`OpenAIEmbeddings` converts text into dense vector representations using OpenAI's embedding API. `Chroma.from_documents()` embeds all document chunks and persists them to disk in a single call.

```python
import os
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embedding_function = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_function,
    persist_directory="./chroma_db"
)
```

### Creating a Retriever

`vectorstore.as_retriever()` wraps the vector store in the `Retriever` interface so it can be used directly in LCEL chains. The `search_kwargs` parameter controls how many chunks are returned (`k`) and which similarity algorithm is used.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)
```

For more precise control, use a similarity score threshold to filter out low-relevance chunks:

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7, "k": 5}
)
```

### Full RAG Chain

The RAG chain combines retrieval with generation. `RunnablePassthrough` passes the user's question to the prompt unchanged, while the retriever fetches relevant document chunks in parallel. Both values are merged into the dictionary that the prompt template receives.

```python
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

embedding_function = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_function
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "Use the following guidelines to answer the question.\n\nGuidelines:\n{guidelines}"),
    ("human", "{copy}")
])

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

rag_chain = (
    {"guidelines": retriever, "copy": RunnablePassthrough()}
    | prompt_template | llm | StrOutputParser()
)

response = rag_chain.invoke("Summarize the guidelines for using LangChain.")

# StrOutputParser already returns a plain string — no .content needed
print(response)
```

> **When to use:** Use a vector store and RAG chain whenever your documents are too large to fit in a single prompt, or when you want the LLM to answer questions based on private or frequently updated content that was not part of its training data.

---

## 17. Quick Reference Cheat Sheet

| Component | Class / Function | Description |
|---|---|---|
| **LLM — OpenAI** | `ChatOpenAI(model=..., api_key=os.getenv(...))` | Chat model backed by OpenAI API |
| **LLM — HuggingFace** | `HuggingFacePipeline.from_model_id(...)` | Local inference via HuggingFace transformers |
| **LLM — Streaming** | `llm.stream("...")` | Yield tokens as they are generated |
| **Prompt — String** | `PromptTemplate.from_template("...{var}...")` | Parameterized string prompt |
| **Prompt — Chat** | `ChatPromptTemplate.from_messages([...])` | Role-tagged message list for chat models |
| **Prompt — Few-Shot** | `FewShotPromptTemplate(examples=[...], ...)` | Prompt with in-context examples |
| **LCEL Pipe** | `component_a \| component_b` | Chain components; output of A feeds input of B |
| **Passthrough** | `RunnablePassthrough()` | Forward input unchanged to the next component |
| **Parser — String** | `StrOutputParser()` | Extract plain string from LLM response |
| **Parser — JSON** | `JsonOutputParser()` | Parse LLM output as a Python dictionary |
| **Parser — Pydantic** | `PydanticOutputParser(pydantic_object=MyModel)` | Validate LLM output against a Pydantic model |
| **Memory — Buffer** | `ConversationBufferMemory(return_messages=True)` | Store full conversation history |
| **Memory — Summary** | `ConversationSummaryMemory(llm=llm)` | Summarize older turns to save context |
| **Loader — PDF** | `PyPDFLoader("file.pdf")` | Load PDF, one Document per page |
| **Loader — CSV** | `CSVLoader(file_path="file.csv")` | Load CSV, one Document per row |
| **Loader — HTML** | `UnstructuredHTMLLoader("file.html")` | Load HTML, strip tags, return text |
| **Loader — Text** | `TextLoader("file.txt")` | Load plain text file as one Document |
| **Loader — Web** | `WebBaseLoader("https://...")` | Fetch web page and extract text |
| **Splitter — Character** | `CharacterTextSplitter(separator="\n", ...)` | Split on a single separator |
| **Splitter — Recursive** | `RecursiveCharacterTextSplitter(separators=[...])` | Try separators in order; prefer natural boundaries |
| **Embeddings** | `OpenAIEmbeddings(model=..., api_key=...)` | Convert text to dense vectors |
| **Vector Store — Create** | `Chroma.from_documents(documents, embedding)` | Embed and persist documents |
| **Vector Store — Load** | `Chroma(persist_directory=..., embedding_function=...)` | Load existing vector store from disk |
| **Retriever** | `vectorstore.as_retriever(search_type=..., search_kwargs=...)` | Wrap vector store for use in chains |
| **Agent** | `create_react_agent(llm=llm, tools=tools)` | Build a ReAct agent with LangGraph |
| **Agent Invoke** | `agent.invoke({"messages": [("human", "...")]})` | Run agent with LangGraph message format |
| **Custom Tool** | `@tool` decorator on a Python function | Expose a function as an agent-callable tool |
| **Built-in Tools** | `load_tools(["serpapi", "llm-math"], llm=llm)` | Load pre-built tools by name |

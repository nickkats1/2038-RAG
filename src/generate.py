from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.0)


SYSTEM_PROMPT = (
    "you will be asked questions by user about the novel: 2038"
    "You will answer the users question given the provided context"
    "the best that you can. If you do not know the answer,"
    "simply state: `I do not know`. Do not make anything up"
    "Answer in under a sentence. If the answer is a single word,"
    "only respond with the single word"
)
    

def generate(query: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "I do not know"

    context = "\n".join([f"- {chunk}" for chunk in context_chunks])

    messages = [
        (
            "system",
            SYSTEM_PROMPT
        ),
        (
            "user",
            f"Context:\n\n{context}\n\nQuestion:\n{query}\n\nAnswer.",
        ),
    ]

    return llm.invoke(messages).text
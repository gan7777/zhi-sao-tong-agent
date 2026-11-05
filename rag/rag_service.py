import sys
from pathlib import Path

# 添加项目根目录到 sys.path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))



from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import VectorStoreService
from util.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory  import chat_model


class RagSummarizeService:
    def __init__(self):
        self.vector_store=VectorStoreService()
        self.retriever=self.vector_store.get_retriever()
        self.prompt_text=load_rag_prompts()
        self.prompt_template=PromptTemplate.from_template(self.prompt_text)
        self.model=chat_model
        self.chain=self.__init__chain()


    def __init__chain(self):
        chain=self.prompt_template| self.model |StrOutputParser()
        return chain

    def retriever_docs(self,query:str)->list[Document]:
        return self.retriever.invoke(query)

    def rag_summarize(self, query: str) -> str:
        context_docs = self.retriever_docs(query)
        # 构建上下文文本
        context = ""
        for idx, doc in enumerate(context_docs, start=1):
            # 确保 doc 是 Document 对象
            if isinstance(doc, Document):
                content = doc.page_content
                metadata = doc.metadata
            else:
                # 如果是字符串，直接使用
                content = str(doc)
                metadata = {}
            context += f"[参考资料{idx}]: 参考资料: {content} | 元数据: {metadata}\n"
        return self.chain.invoke(
            {
                "input":query,
                "context":context,

            }
        )
if __name__=="__main__":
    rag=RagSummarizeService()
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))


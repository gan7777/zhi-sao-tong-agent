import sys
from pathlib import Path

# 添加项目根目录到 sys.path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 修正：所有导入统一使用 util
from util.config_handler import chroma_conf
from util.path_tool import get_abs_path
from util.logger_handler import logger
from util.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from model.factory import embed_model


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,  # 修正：embeddings_function → embedding_function
            persist_directory=chroma_conf["persist_directory"]
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],  # 修正：separator → separators
            length_function=len
        )

    def get_retriever(self):
        """按 config/chroma.yml 的 retrieval_mode 选择检索器。
        vector=纯向量（原始行为），hybrid=BM25+向量 RRF 融合。
        保留开关是为了出问题时能一行配置回退，也方便做前后对比评测。
        """
        mode = chroma_conf.get("retrieval_mode", "vector")
        if mode == "hybrid":
            return self.get_hybrid_retriever()
        return self.get_vector_retriever()

    def get_vector_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def get_hybrid_retriever(self):
        from rag.hybrid_retriever import HybridRetriever
        return HybridRetriever(
            self.vector_store,
            k=chroma_conf["k"],
            pool=chroma_conf.get("hybrid_pool", 10),
            rrf_k=chroma_conf.get("rrf_k", 60),
        )

    def check_md5_hex(self, md5_for_check: str):  # 修正：添加 self 参数
        md5_path = get_abs_path(chroma_conf["md5_hex_store"])
        if not os.path.exists(md5_path):
            with open(md5_path, "w", encoding="utf-8") as f:
                pass
            return False
        with open(md5_path, "r", encoding="utf-8") as f:
            for line in f.readlines():
                line = line.strip()
                if line == md5_for_check:
                    return True
        return False

    def save_md5_hex(self, md5_for_check: str):  # 修正：添加 self 参数
        md5_path = get_abs_path(chroma_conf["md5_hex_store"])
        with open(md5_path, "a", encoding="utf-8") as f:
            f.write(md5_for_check + "\n")

    def get_file_document(self, read_path: str):  # 修正：添加 self 参数
        if read_path.endswith("txt"):
            return txt_loader(read_path)
        if read_path.endswith("pdf"):
            return pdf_loader(read_path)
        return []

    def load_document(self):
        # 修正：使用 get_abs_path 获取 data 目录的绝对路径
        data_dir = get_abs_path(chroma_conf["data_path"])

        allowed_file_path = listdir_with_allowed_type(
            data_dir,
            tuple(chroma_conf["allow_knowledge_file_type"])
            # 修正：allow_knowledge_file_type → allowed_knowledge_file_type
        )
        for path in allowed_file_path:
            md5_hex = get_file_md5_hex(path)

            if self.check_md5_hex(md5_hex):  # 修正：添加 self
                logger.info(f"[加载知识库] {path} 内容已经存在知识库，跳过")
                continue

            try:
                document = self.get_file_document(path)  # 修正：添加 self
                if not document:
                    logger.warning(f"[加载知识库] {path} 内没有有效内容，跳过")
                    continue

                split_document = self.spliter.split_documents(document)
                if not split_document:
                    logger.warning(f"[加载知识库] {path} 分片没有有效文本内容，跳过")
                    continue

                self.vector_store.add_documents(split_document)  # 修正：add_docunment → add_documents
                self.save_md5_hex(md5_hex)  # 修正：添加 self
                logger.info(f"[加载知识库] {path} 内容加载成功")
            except Exception as e:
                logger.error(f"[加载知识库] {path} 加载失败: {str(e)}", exc_info=True)


if __name__ == "__main__":
    vs = VectorStoreService()
    vs.load_document()

    retriever = vs.get_retriever()
    res = retriever.invoke("迷路")

    for r in res:
        print(r.page_content)
        print("-" * 10)
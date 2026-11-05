import os
import hashlib
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from .logger_handler import logger


def get_file_md5_hex(filepath: str) -> str:
    """获取文件的 MD5 十六进制字符串"""
    if not os.path.exists(filepath):
        logger.error(f"[md5计算] 文件 {filepath} 不存在")
        return None
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算] 路径 {filepath} 不是文件")
        return None

    md5_obj = hashlib.md5()
    chunk_size = 4096
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()
    except Exception as e:
        logger.error(f"计算文件 {filepath} MD5 失败: {str(e)}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple) -> list:
    """返回文件夹内指定后缀的文件列表"""
    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type] {path} 不是文件夹")
        return []

    files = []
    for f in os.listdir(path):   # 修正：使用 os.listdir
        if f.endswith(allowed_types):
            files.append(os.path.join(path, f))

    return files


def pdf_loader(filepath: str, password: str = None) -> list[Document]:
    """加载 PDF 文件，返回 Document 列表"""
    try:
        loader = PyPDFLoader(filepath, password=password)
        return loader.load()
    except Exception as e:
        logger.error(f"[pdf_loader] 加载 {filepath} 失败: {str(e)}")
        return []


def txt_loader(filepath: str) -> list[Document]:
    """加载 TXT 文件，返回 Document 列表"""
    try:
        loader = TextLoader(filepath, encoding="utf-8")
        return loader.load()
    except Exception as e:
        logger.error(f"[txt_loader] 加载 {filepath} 失败: {str(e)}")
        return []
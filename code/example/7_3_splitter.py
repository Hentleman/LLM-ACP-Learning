#example\7_3_splitter.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

from mylib.rag import evaluate_splitter

from llama_index.core import SimpleDirectoryReader

question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''

documents = SimpleDirectoryReader('./docs').load_data()


# Token切片
from llama_index.core.node_parser.text.token import TokenTextSplitter
token_splitter = TokenTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
evaluate_splitter(token_splitter, documents, question, ground_truth, "Token")


# 句子切片
from llama_index.core.node_parser.text import SentenceSplitter
sentence_splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)
evaluate_splitter(sentence_splitter, documents, question, ground_truth, "Sentence")


# 句子窗口切片
from llama_index.core.node_parser.text import SentenceWindowNodeParser
sentence_window_splitter = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text"
)
evaluate_splitter(sentence_window_splitter, documents, question, ground_truth, "Sentence Window")


# 语义切片
from llama_index.core.node_parser.text import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
semantic_splitter = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=HuggingFaceEmbedding(
        model_name="..\\models\\bge-small-zh-v1.5"
    ))
evaluate_splitter(semantic_splitter, documents, question, ground_truth, "Semantic")


# Markdown切片
from llama_index.core.node_parser.file import MarkdownNodeParser
markdown_splitter = MarkdownNodeParser()
evaluate_splitter(markdown_splitter, documents, question, ground_truth, "Markdown")
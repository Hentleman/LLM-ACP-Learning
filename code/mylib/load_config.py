# load_config.py
import sys
import os
import json

# 获取当前脚本所在的绝对目录
script_dir = os.path.dirname(os.path.abspath(__file__))
# 切换到脚本所在目录的父级下的 course_core (这里需根据实际结构调整)
target_dir = os.path.dirname(script_dir)
os.chdir(target_dir)
sys.path.insert(0, os.getcwd())

def load_key():
    config_file = 'config/config.json'
    if os.path.exists(config_file):
        with open(config_file) as f:
            if f:
                config = json.load(f)
                if config:
                    os.environ["API_KEY"] = config["API_KEY"]
                    return
            
    # 弹窗输入
    # root = tk.Tk()
    # root.withdraw()

    # user_input = simpledialog.askstring('请输入API Key', '请输入API Key：', parent=root)
    
    # while not user_input:
    #     user_input = simpledialog.askstring('请输入API Key', '请输入API Key：', parent=root)
    #     if user_input:
    #         break
    
    # config = {'API_KEY' : user_input}
    # with open(config_file, 'w', encoding='utf-8') as f:
    #     json.dump(config, f, ensure_ascii=False, indent=2)
        
    # os.environ['API_KEY'] = config['API_KEY']

    # root.destroy()
    
    # 命令行输入，**getpass会隐藏用户输入**
    import getpass
    apikey = getpass.getpass("未找到存放Key的文件，请输入你的api_key:").strip()
    
    config = {'API_KEY' : apikey}
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        
    os.environ['API_KEY'] = config['API_KEY']
    # 生产环境中请勿将 API Key 输出到日志中，避免泄露   
    print(f'''你配置的 API Key 是：{os.environ['API_KEY']}''')
        
def load_nltk():
    import zipfile
    import requests
    from pathlib import Path
    import nltk
    """
    检查并加载 NLTK 离线资源。
    核心逻辑：将资源解压到 LlamaIndex 强制要求的 _static/nltk_cache 子目录下。
    """
    # 1. 基础根目录
    base_dir = Path("/mnt/workspace/llm_learn/nltk_data")
    
    # 2. 【关键】LlamaIndex 真正搜索的物理深层目录
    # 如果不解压到这里，它就会报 LookupError
    actual_cache_dir = base_dir / "_static" / "nltk_cache"
    
    # 资源配置表
    resources = {
        "tokenizers/punkt": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/punkt.zip",
        "tokenizers/punkt_tab": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/punkt_tab.zip",
        "corpora/stopwords": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/stopwords.zip"
    }

    # 3. 设置环境变量，对齐搜索路径
    # 告诉 LlamaIndex：缓存根目录是 base_dir (它会自动往后拼 _static/nltk_cache)
    os.environ["LLAMA_INDEX_CACHE_DIR"] = str(base_dir.resolve())
    # 告诉 NLTK 库：直接去最深层目录找
    os.environ["NLTK_DATA"] = str(base_dir.resolve())
    
    if str(base_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(base_dir.resolve()))

    # 4. 循环检查并按需下载
    actual_cache_dir.mkdir(parents=True, exist_ok=True)
    any_downloaded = False
    
    for sub_path, url in resources.items():
        # 物理检查点，例如：.../nltk_data/_static/nltk_cache/tokenizers/punkt
        check_point = actual_cache_dir / sub_path
        
        if check_point.exists():
            continue
        
        any_downloaded = True
        zip_name = Path(url).name
        print(f"📦 正在初始化离线资源: {zip_name}...")
        
        try:
            # 建立父目录 (例如 tokenizers/ 或 corpora/)
            parent_dir = check_point.parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            
            # 下载 ZIP
            zip_file_path = parent_dir / zip_name
            response = requests.get(url, timeout=60, stream=True)
            response.raise_for_status()
            
            with open(zip_file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
            
            # 解压到当前父目录
            with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
                zip_ref.extractall(parent_dir)
            
            zip_file_path.unlink()
            print(f"✅ {zip_name} 处理成功")
            
        except Exception as e:
            print(f"❌ {zip_name} 初始化失败: {e}")

    if not any_downloaded:
        print(f"💡 环境检查：离线资源已在 {actual_cache_dir} 就绪。")
    else:
        print(f"✅ 资源已成功解压至对齐目录。")
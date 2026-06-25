# load_config.py
import sys, os, json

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
        
import pickle
import pprint

def print_full_pickle(file_path):
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            
        # 使用pprint美化打印
        pp = pprint.PrettyPrinter(indent=4, depth=None, width=200)
        print("===== 完整Pickle内容 =====")
        pp.pprint(data)
        print("==========================")
        
    except Exception as e:
        print(f"读取失败: {str(e)}")

# 使用示例（替换为你的文件路径）
print_full_pickle("./stat/merged_stats.pkl")
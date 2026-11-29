"""
远程策略服务器配置示例。

服务器实例变化时必须检查：host、port、password。
模型路径变化时修改：policy_path。
通常不需要修改：user、local_port、remote_port、policy_device。

启动顺序：
1. 在远程服务器上运行 python3 scripts/serve_lerobot_policy.py --host 127.0.0.1 --port 8080 --fps 30。
2. 在本机运行 python3 scripts/run_policy_client.py（自动建立 SSH 隧道连接）。
"""

# 是否默认启用远程推理
enabled = False

# 服务器 IP 地址
host = "服务器IP"

# 云平台映射的 SSH 端口
port = 22

# SSH 登录用户
user = "root"

# SSH 登录密码
password = "服务器密码"

# 本机 SSH 隧道端口
local_port = 18080

# 服务器上的策略服务端口
remote_port = 8080

# 服务器上的模型 checkpoint 路径
policy_path = "/path/to/pretrained_model"

# 服务器推理设备
policy_device = "cuda"

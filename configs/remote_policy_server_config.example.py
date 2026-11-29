"""
远程策略服务器配置示例。

服务器实例变化时检查：host、port、password。
默认运行的模型 ID：policy_id（对应云端 /root/gpufree-data/remote_infer_ckpt/<policy_id>）。

启动顺序：
1. 在远程服务器上运行：
   python3 remote_infer/serve_lerobot_policy.py
   （或服务端直接指定固定权重：--policy_path /path/to/ckpt）
2. 在本机运行：
   python3 scripts/run_policy_client.py --id act_so101_table_30k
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

# 默认请求的模型 ID（服务端在 remote_infer_ckpt 目录下自动查找）
policy_id = "act_so101_table_30k"

# 服务器推理设备
policy_device = "cuda"

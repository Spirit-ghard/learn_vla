"""
远程策略服务器配置示例。

服务器实例变化时检查：host、port、password。
模型参数（policy_type / actions_per_chunk / rename_map）均由服务端从 checkpoint 的
config.json 与 train_config.json 自动解析，客户端只需传 --id 与 --prompt 即可启动任意模型。

启动顺序：
1. 在远程服务器上运行：
   /root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py
   （或服务端直接指定固定权重：--policy_path /path/to/ckpt）
2. 在本机运行（必填 --id 与 --prompt，默认双相机 front+wrist）：
   python3 scripts/run_policy_client.py \
     --task fruits \
     --id smolvla_orange_red_bowl_20k \
     --prompt "Pick up the orange and place it in the red bowl."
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

# 可选：默认请求的模型 ID（建议留空，启动客户端时通过 --id 显式传入）
policy_id = None

# 服务器推理设备
policy_device = "cuda"

"""
用户登录验证模块
支持用户名密码校验和错误提示
"""

import hashlib
import getpass
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class LoginError(Enum):
    """登录错误类型枚举"""
    USER_NOT_FOUND = "用户名不存在"
    WRONG_PASSWORD = "密码错误"
    ACCOUNT_LOCKED = "账户已被锁定"
    EMPTY_USERNAME = "用户名不能为空"
    EMPTY_PASSWORD = "密码不能为空"
    INVALID_FORMAT = "用户名格式不正确"


@dataclass
class User:
    """用户数据结构"""
    username: str
    password_hash: str
    failed_attempts: int = 0
    is_locked: bool = False

    @staticmethod
    def hash_password(password: str) -> str:
        """对密码进行SHA256哈希处理"""
        return hashlib.sha256(password.encode()).hexdigest()


class LoginValidator:
    """
    用户登录验证器
    
    支持功能：
    - 用户注册
    - 用户登录验证
    - 账户锁定机制（连续失败3次后锁定）
    - 密码哈希存储
    """
    
    # 默认用户数据存储（实际项目中应使用数据库）
    _users: dict[str, User] = {}
    
    # 配置
    MAX_FAILED_ATTEMPTS = 3  # 最大失败尝试次数
    LOCKOUT_DURATION = 300   # 锁定时长（秒），预留接口
    
    def __init__(self):
        # 初始化演示用户
        self._init_demo_users()
    
    def _init_demo_users(self):
        """初始化演示用户"""
        demo_users = [
            ("admin", "admin123"),
            ("user", "password"),
            ("test", "test123")
        ]
        for username, password in demo_users:
            self.register(username, password)
    
    def register(self, username: str, password: str) -> tuple[bool, str]:
        """
        注册新用户
        
        Args:
            username: 用户名
            password: 密码
            
        Returns:
            (成功标志, 消息)
        """
        # 输入校验
        if not username or not username.strip():
            return False, LoginError.EMPTY_USERNAME.value
        
        if not password:
            return False, LoginError.EMPTY_PASSWORD.value
        
        if not self._validate_username_format(username):
            return False, LoginError.INVALID_FORMAT.value
        
        # 检查用户是否已存在
        if username in self._users:
            return False, f"用户名 '{username}' 已存在"
        
        # 创建用户（密码哈希存储）
        self._users[username] = User(
            username=username,
            password_hash=User.hash_password(password)
        )
        return True, f"用户 '{username}' 注册成功"
    
    def login(self, username: str, password: str) -> tuple[bool, str]:
        """
        用户登录验证
        
        Args:
            username: 用户名
            password: 密码
            
        Returns:
            (成功标志, 消息/错误提示)
        """
        # 输入校验
        if not username or not username.strip():
            return False, LoginError.EMPTY_USERNAME.value
        
        if not password:
            return False, LoginError.EMPTY_PASSWORD.value
        
        # 检查用户是否存在
        if username not in self._users:
            return False, LoginError.USER_NOT_FOUND.value
        
        user = self._users[username]
        
        # 检查账户是否被锁定
        if user.is_locked:
            remaining = self._get_lockout_remaining(user)
            return False, f"{LoginError.ACCOUNT_LOCKED.value}，请 {remaining} 秒后重试"
        
        # 验证密码
        if user.password_hash != User.hash_password(password):
            user.failed_attempts += 1
            
            # 检查是否达到锁定阈值
            if user.failed_attempts >= self.MAX_FAILED_ATTEMPTS:
                user.is_locked = True
                return False, f"{LoginError.WRONG_PASSWORD.value}，账户已被锁定（失败 {user.failed_attempts} 次）"
            
            remaining = self.MAX_FAILED_ATTEMPTS - user.failed_attempts
            return False, f"{LoginError.WRONG_PASSWORD.value}，剩余 {remaining} 次尝试机会"
        
        # 登录成功，重置失败计数
        user.failed_attempts = 0
        user.is_locked = False
        return True, f"欢迎回来，{username}！"
    
    def unlock(self, username: str) -> tuple[bool, str]:
        """手动解锁用户（管理员功能）"""
        if username not in self._users:
            return False, LoginError.USER_NOT_FOUND.value
        
        user = self._users[username]
        user.is_locked = False
        user.failed_attempts = 0
        return True, f"用户 '{username}' 已解锁"
    
    def _validate_username_format(self, username: str) -> bool:
        """验证用户名格式（字母、数字、下划线，3-20位）"""
        import re
        return bool(re.match(r'^[a-zA-Z0-9_]{3,20}$', username))
    
    def _get_lockout_remaining(self, user: User) -> int:
        """获取锁定剩余时间（秒）"""
        # 此处可实现基于时间的自动解锁逻辑
        return self.LOCKOUT_DURATION
    
    def list_users(self) -> list[str]:
        """列出所有用户名（调试用）"""
        return list(self._users.keys())


# ============ 命令行交互式测试 ============

def interactive_login():
    """交互式登录测试"""
    validator = LoginValidator()
    
    print("=" * 50)
    print("       用户登录系统")
    print("=" * 50)
    print(f"演示用户: admin, user, test")
    print(f"密码均为: admin123, password, test123")
    print("=" * 50)
    
    while True:
        print("\n请选择操作：")
        print("1. 登录")
        print("2. 注册新用户")
        print("3. 解锁用户")
        print("4. 退出")
        
        choice = input("\n请输入选项 (1-4): ").strip()
        
        if choice == "1":
            username = input("用户名: ").strip()
            password = getpass.getpass("密码: ")  # 隐藏密码输入
            success, message = validator.login(username, password)
            print(f"\n结果: {message}")
            
        elif choice == "2":
            username = input("新用户名: ").strip()
            password = getpass.getpass("密码: ")
            confirm = getpass.getpass("确认密码: ")
            
            if password != confirm:
                print("\n结果: 两次密码不一致")
            else:
                success, message = validator.register(username, password)
                print(f"\n结果: {message}")
                
        elif choice == "3":
            username = input("要解锁的用户名: ").strip()
            success, message = validator.unlock(username)
            print(f"\n结果: {message}")
            
        elif choice == "4":
            print("\n感谢使用，再见！")
            break
            
        else:
            print("\n无效选项，请重新选择")


if __name__ == "__main__":
    interactive_login()

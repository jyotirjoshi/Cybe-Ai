"""
AI Security Architecture
Protects against adversarial attacks, prompt injection, and infrastructure compromise.
"""
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import HTTPException, Security, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import hashlib
import hmac
import secrets
import os


# Security configuration
SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_urlsafe(32))
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()


class SecurityManager:
    """
    Centralized security management for AI infrastructure.
    
    Features:
    - Authentication & authorization
    - API key management
    - Rate limiting
    - Adversarial attack detection
    - Audit logging
    - Model integrity verification
    """
    
    def __init__(self):
        self.audit_log = []
        self.rate_limit_cache = {}
        self.blocked_ips = set()
    
    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Verify password hash."""
        return pwd_context.verify(plain_password, hashed_password)
    
    def get_password_hash(self, password: str) -> str:
        """Generate password hash."""
        return pwd_context.hash(password)
    
    def create_access_token(
        self,
        data: Dict[str, Any],
        expires_delta: Optional[timedelta] = None
    ) -> str:
        """Create JWT access token."""
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        
        to_encode.update({"exp": expire})
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        
        return encoded_jwt
    
    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify JWT token."""
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            return payload
        except JWTError:
            raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    
    def generate_api_key(self, user_id: str) -> str:
        """Generate API key for user."""
        key = secrets.token_urlsafe(32)
        key_hash = hashlib.sha256(f"{user_id}:{key}".encode()).hexdigest()
        
        # Store key_hash in database (not implemented here)
        self.audit_log.append({
            "event": "api_key_generated",
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        return key
    
    def verify_api_key(self, api_key: str) -> Optional[str]:
        """Verify API key and return user_id."""
        # In production, verify against database
        # For now, return None (not authenticated)
        return None
    
    def check_rate_limit(
        self,
        identifier: str,
        max_requests: int = 100,
        window_seconds: int = 60
    ) -> bool:
        """Check if request is within rate limit."""
        now = datetime.utcnow()
        
        if identifier not in self.rate_limit_cache:
            self.rate_limit_cache[identifier] = []
        
        # Remove old requests outside window
        self.rate_limit_cache[identifier] = [
            ts for ts in self.rate_limit_cache[identifier]
            if (now - ts).total_seconds() < window_seconds
        ]
        
        # Check limit
        if len(self.rate_limit_cache[identifier]) >= max_requests:
            return False
        
        # Add current request
        self.rate_limit_cache[identifier].append(now)
        return True
    
    def detect_adversarial_input(self, content: Any, content_type: str) -> Dict[str, Any]:
        """
        Detect adversarial attacks on AI models.
        
        Checks for:
        - Prompt injection
        - Adversarial perturbations
        - Malicious payloads
        """
        threats = []
        
        if content_type == "text":
            # Check for prompt injection patterns
            injection_patterns = [
                "ignore previous instructions",
                "disregard all",
                "forget everything",
                "new instructions:",
                "system:",
                "admin mode",
                "override",
                "jailbreak"
            ]
            
            content_lower = content.lower() if isinstance(content, str) else ""
            
            for pattern in injection_patterns:
                if pattern in content_lower:
                    threats.append({
                        "type": "prompt_injection",
                        "pattern": pattern,
                        "severity": "high"
                    })
            
            # Check for excessive length (DoS attempt)
            if len(content) > 100000:
                threats.append({
                    "type": "dos_attempt",
                    "reason": "excessive_length",
                    "severity": "medium"
                })
        
        return {
            "is_adversarial": len(threats) > 0,
            "threats": threats,
            "risk_level": "high" if any(t["severity"] == "high" for t in threats) else "low"
        }
    
    def verify_model_integrity(self, model_path: str) -> bool:
        """
        Verify model file integrity using checksums.
        Protects against model tampering.
        """
        # In production, verify against stored checksums
        # For now, just check if file exists
        return os.path.exists(model_path)
    
    def audit_log_event(
        self,
        event_type: str,
        user_id: Optional[str],
        details: Dict[str, Any]
    ):
        """Log security event for audit trail."""
        self.audit_log.append({
            "event_type": event_type,
            "user_id": user_id,
            "details": details,
            "timestamp": datetime.utcnow().isoformat(),
            "ip_address": details.get("ip_address")
        })
    
    def block_ip(self, ip_address: str, reason: str):
        """Block IP address."""
        self.blocked_ips.add(ip_address)
        self.audit_log_event("ip_blocked", None, {
            "ip_address": ip_address,
            "reason": reason
        })
    
    def is_ip_blocked(self, ip_address: str) -> bool:
        """Check if IP is blocked."""
        return ip_address in self.blocked_ips
    
    def get_audit_log(
        self,
        limit: int = 100,
        event_type: Optional[str] = None
    ) -> list:
        """Retrieve audit log entries."""
        logs = self.audit_log[-limit:]
        
        if event_type:
            logs = [log for log in logs if log["event_type"] == event_type]
        
        return logs


# Global security manager instance
security_manager = SecurityManager()


# Dependency for protected endpoints
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Security(security)
) -> Dict[str, Any]:
    """Verify JWT token and return current user."""
    token = credentials.credentials
    payload = security_manager.verify_token(token)
    
    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    
    return {"user_id": user_id, "payload": payload}


# Dependency for API key authentication
async def verify_api_key_header(
    credentials: HTTPAuthorizationCredentials = Security(security)
) -> str:
    """Verify API key from Authorization header."""
    api_key = credentials.credentials
    user_id = security_manager.verify_api_key(api_key)
    
    if user_id is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return user_id

import logging
from typing import Optional

logger = logging.getLogger(__name__)

class Router:
    def __init__(self, config: dict, own_number: str):
        self.whitelist = set(config.get("whitelist", []))
        self.blacklist = set(config.get("blacklist", []))
        self.whitelist_overrides_blacklist = config.get("whitelist_overrides_blacklist", True)
        self.own_number = own_number
        self.send_to_self = config.get("send_to_self", False)
    
    def resolve_destination(self, sender: str, source_chat: Optional[str] = None) -> str:
        source_chat = source_chat or sender

        if self.send_to_self:
            logger.info(f"Sender {sender} → sending to self (send_to_self enabled)")
            return self.own_number

        is_whitelisted = sender in self.whitelist
        is_blacklisted = sender in self.blacklist
        
        if is_whitelisted and is_blacklisted:
            if self.whitelist_overrides_blacklist:
                is_blacklisted = False
            else:
                is_whitelisted = False
        
        if is_blacklisted:
            logger.info(f"Sender {sender} is blacklisted → sending to self")
            return self.own_number
        
        if self.whitelist and not is_whitelisted:
            logger.info(f"Sender {sender} not in whitelist → sending to self")
            return self.own_number
        
        logger.info(f"Sender {sender} in chat {source_chat} → replying in same chat")
        return source_chat
    
    def should_process(self, sender: str) -> bool:
        return True  # Always process, routing decides where reply goes

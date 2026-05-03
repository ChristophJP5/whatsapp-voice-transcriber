import pytest
from src.retry import retry

class TestRetry:
    def test_retry_succeeds_first_time(self):
        @retry(max_attempts=3, delay=0.1, backoff=1.0)
        def always_works():
            return "success"
        
        assert always_works() == "success"
    
    def test_retry_succeeds_after_failures(self):
        call_count = 0
        
        @retry(max_attempts=3, delay=0.1, backoff=1.0)
        def fails_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError(f"Failure {call_count}")
            return "success"
        
        assert fails_twice() == "success"
        assert call_count == 3
    
    def test_retry_exhausted_raises(self):
        call_count = 0
        
        @retry(max_attempts=2, delay=0.1, backoff=1.0)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise RuntimeError("Always fails")
        
        with pytest.raises(RuntimeError, match="Always fails"):
            always_fails()
        
        assert call_count == 2
    
    def test_retry_with_custom_exceptions(self):
        @retry(max_attempts=2, delay=0.1, exceptions=(ValueError,))
        def raises_type_error():
            raise TypeError("Should not be caught")
        
        with pytest.raises(TypeError):
            raises_type_error()

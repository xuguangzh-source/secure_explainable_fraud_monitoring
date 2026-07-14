from src.data_generator import generate

def test_data():
    assert len(generate(100))==100

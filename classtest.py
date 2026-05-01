class Test:
    def __init__(self):
        print("test_class constructor")
        list_elements = [1,2,3]
        list_elements_dict = {"name": "vinayak"}
        print(list_elements_dict.get("name"))
        print(list_elements[1])
    def test_class(self):
        print("test_class method")


obj = Test()
obj.test_class()
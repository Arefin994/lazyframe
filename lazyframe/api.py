from .core.dataframe import LazyFrame


class LazyFrameAPI:
    def load(self, data):
        return LazyFrame.from_data(data)


lf = LazyFrameAPI()

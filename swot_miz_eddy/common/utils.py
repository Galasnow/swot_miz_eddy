import logging
import time
from typing import Callable

# Path("a/b/c").mkdir(parents=True, exist_ok=True)
# def create_folder(path: str | os.PathLike):
#     existence = Path(path).is_dir()
#     if not existence:
#         os.makedirs(path)

def initial_logging_formatter():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(filename)s %(funcName)s [line:%(lineno)d] %(levelname)s %(message)s')

    # screen print
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)


def init_worker_logger(log_file_path):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(processName)s %(filename)s %(funcName)s [line:%(lineno)d] %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(log_file_path, mode='a', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )


def save_log(log_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, encoding='utf8')
    formatter = logging.Formatter('%(asctime)s %(filename)s %(funcName)s [line:%(lineno)d] %(levelname)s %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    
def time_it(func: Callable):
    """ decorator used to calculate time, use @time_it in front of any function definition """

    def wrapper(*args, **kwargs):
        time_start = time.time()
        ret = func(*args, **kwargs)
        time_end = time.time()
        logging.info(f'consumed time of "{getattr(func, "__name__")}" is : {str(time_end - time_start)} s')
        return ret

    return wrapper

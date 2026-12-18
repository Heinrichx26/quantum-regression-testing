import subprocess
import tempfile
import os
import shutil
import csv
from pathlib import Path


class PICTWrapper:
    """
    PICT 命令行工具的 Python 封装类
    自动从环境变量或系统 PATH 中查找 pict 可执行文件

    示例用法:
    >>> pict = PICTWrapper()  # 自动查找可执行文件
    >>> model = '''
    ... Type: Primary, Logical, Single, Span, Stripe
    ... Size: 10, 100, 500, 1000, 5000, 10000, 40000
    ... Format: FAT, FAT32, NTFS
    ... '''
    >>> results = pict.generate(model=model)
    """

    def __init__(self, pict_path: str | None = None):
        """
        初始化 PICT 封装器

        :param pict_path: (可选) 手动指定 PICT 可执行文件路径
        """
        self.pict_path = self._resolve_pict_path(pict_path)
        if not self.pict_path:
            raise EnvironmentError(
                "PICT executable not found. "
                "Please install PICT and ensure it's in your PATH, "
                "or set the PICT_PATH environment variable."
            )
        print(f"Using PICT executable at: {self.pict_path}")

    def _resolve_pict_path(self, user_path: str | None) -> Path | None:
        """解析 PICT 可执行文件路径的优先级"""
        # 1. 用户指定的路径
        if user_path:
            path = Path(user_path)
            if path.exists():
                return path.resolve()

        # 2. 环境变量 PICT_PATH
        env_path = os.environ.get("PICT_PATH")
        if env_path:
            path = Path(env_path)
            if path.exists():
                return path.resolve()

        # 3. 系统 PATH 中的可执行文件
        exe_name = "pict"
        if found_path := shutil.which(exe_name):
            return Path(found_path)

        # 4. 尝试常见安装位置 (仅作为后备)
        common_paths = [
            Path("/usr/local/bin/pict"),
            Path("/opt/homebrew/bin/pict"),
            Path("C:/Program Files/PICT/pict.exe"),
            Path.home() / "bin" / "pict",
            Path(__file__).parent / "pict.exe",
        ]

        for path in common_paths:
            if path.exists():
                return path

        return None

    def generate(
        self,
        qubit_nums: int,
        seeding_file: Path | None = None,
        options: list[str] | None = None,
    ) -> list[str]:
        """
        执行 PICT 并返回结构化结果

        :param qubit_nums: 模型定义, 通过qubit数量自动生成, 无需给出参数名称
        :param seeding_file: 种子文件（字符串或文件路径）
        :param options: 命令行选项列表（如 ["/o:3", "/d:;"]）
        :return: 测试用例字典列表
        """
        # 处理临时文件
        model = '\n'.join(self._generate_model_for_pict(qubit_nums))
        model_file = self._prepare_input(model)
        seed_file = self._prepare_input(seeding_file) if seeding_file else None

        try:
            # 构建命令
            cmd = [str(self.pict_path), str(model_file)]

            if seed_file:
                cmd.extend(["/e:", str(seed_file)])

            if options:
                cmd.extend(options)

            # 执行命令
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",  # 处理编码错误
                check=True,
            )

            # 解析输出
            return self._parse_output(result.stdout)

        except subprocess.CalledProcessError as e:
            error_msg = (
                f"PICT execution failed with code {e.returncode}:\n"
                f"Command: {' '.join(cmd)}\n"
                f"Error output:\n{e.stderr}"
            )
            raise RuntimeError(error_msg) from e

        finally:
            # 清理临时文件
            if isinstance(model, str):
                model_file.unlink(missing_ok=True)
            if seeding_file and isinstance(seeding_file, str):
                if seed_file:  # 确保 seed_file 已定义
                    seed_file.unlink(missing_ok=True)

    @staticmethod
    def _prepare_input(input_data: str|Path) -> Path:
        """
        QuCAT只有0,1能够作为取值范围, 可以自动生成
        """
        if isinstance(input_data, Path):
            return input_data

        if isinstance(input_data, str):
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(input_data)
                return Path(tmp.name)

        raise TypeError("Input must be string or Path object")

    @staticmethod
    def _generate_model_for_pict(qubit_nums: int):
        return [f'q{qubit_idx}:0,1' for qubit_idx in range(qubit_nums)]

    def _parse_output(self, output: str) -> list[str]:
        """解析 PICT 的制表符分隔输出"""
        # 检测实际使用的分隔符, pict的返回值是保存的文件位置
        first_line = output.splitlines()[0] if output else ""
        delimiter = "\t" if "\t" in first_line else ","

        reader = csv.DictReader(output.splitlines(), delimiter=delimiter)
        header = next(reader)  # 读取标题行

        # 处理剩余行，将每行值组合为二进制字符串
        binary_strings = []
        for row in reader:
            # 将行中的每个值转换为字符并连接成二进制字符串
            binary_str = ''.join(str(value) for value in row.values())
            binary_strings.append(binary_str)

        return binary_strings

    def get_version(self) -> str:
        """获取 PICT 版本信息"""
        try:
            result = subprocess.run(
                [str(self.pict_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            # 从输出中提取版本信息
            for line in result.stdout.splitlines():
                if "version" in line.lower():
                    return line.strip()
            return "Version information not found"
        except subprocess.CalledProcessError as e:
            return f"Error retrieving version: {e.stderr}"


if __name__ == "__main__":
    PICTWrapper().generate(
        4,
        None,
    )

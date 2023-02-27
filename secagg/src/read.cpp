#include <fstream>
#include <iostream>
#include <string>

void read_binary(const std::string &file_path, u_int32_t *data, int size) {
  std::ifstream in_file;
  in_file.open(file_path, std::ios::binary | std::ios::in);
  in_file.read((char *)data, size * sizeof(float));
  in_file.close();
}

int main() {
  std::string file_path = "../../input_vectors.bin";
  int size = 100 * 33;

  // 使用stack上空间来创建数组，有大小限制，不推荐
  // float params[size];

  // 使用new来构建heap上空间, 无大小限制，但需要自己释放内存
  u_int32_t *params = new u_int32_t[size];
  read_binary(file_path, params, size);

  // 打印前10个参数
  for (int i = 0; i < 10; i++) {
    std::cout << params[i] << std::endl;
  }

  delete[] params;
}

// MiniCPM5 tokenizer pipeline regression: encode/decode against the reference (Hugging Face
// tokenizers) ids for the real tokenizer files. Runs only when NINFER_MINICPM5_TOKENIZER_DIR
// names the official tokenizer.json/tokenizer_config.json/generation_config.json (skipped
// otherwise, like the Glimmer tokenizer test's real-files comparison).
#include "models/qwen3_5/frontend/tokenizer.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::models::qwen3_5::frontend::Tokenizer;
using ninfer::models::qwen3_5::frontend::TokenizerResources;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string read_optional(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct Case {
    std::string text;
    std::vector<int> ids;  // reference ids without the post-processor BOS (the template writes it)
};

} // namespace

int main() {
    const char* dir_env = std::getenv("NINFER_MINICPM5_TOKENIZER_DIR");
    if (dir_env == nullptr) {
        std::cout << "SKIP minicpm5 tokenizer (NINFER_MINICPM5_TOKENIZER_DIR unset)\n";
        return 0;
    }
    const std::string dir = dir_env;
    const Tokenizer tokenizer(TokenizerResources{read_file(dir + "/tokenizer.json"),
                                                 read_file(dir + "/tokenizer_config.json"),
                                                 read_optional(dir + "/generation_config.json")});
    const std::vector<Case> cases = {
        {"Explain why the sky is blue in two sentences.",
         {77524, 3212, 285, 9467, 357, 5863, 310, 947, 15046, 35}},
        {"The capital of France is Paris in 2024. Room 7391 costs 12345 dollars.",
         {608, 4894, 304, 6918, 357, 8181, 310, 242, 1734, 41, 35, 24283, 242, 18040, 38, 5816, 242,
          5645, 1266, 12179, 35}},
        {"123456789", {5645, 12740, 17371}},  // digits split in threes before the word regex
        {"Order 66: pay 1000000 in 3.14159 days!",
         {26060, 242, 1525, 47, 3266, 242, 1387, 791, 37, 310, 242, 40, 35, 6876, 2526, 3036, 22}},
        {"<s>hello</s>", {0, 59800, 1}},
        {"", {}},
        {"   ", {394}},
        {"caf\xc3\xa9 42", {88, 51755, 242, 2189}},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const std::vector<int> ids = tokenizer.encode(c.text);
        if (ids != c.ids) {
            std::cerr << "FAIL encode <" << c.text << ">: got";
            for (const int id : ids) { std::cerr << ' ' << id; }
            std::cerr << " want";
            for (const int id : c.ids) { std::cerr << ' ' << id; }
            std::cerr << '\n';
            ++failures;
            continue;
        }
        if (tokenizer.decode(ids) != c.text) {
            std::cerr << "FAIL roundtrip <" << c.text << ">\n";
            ++failures;
        }
    }
    if (failures != 0) { return 1; }
    std::cout << "OK minicpm5 tokenizer\n";
    return 0;
}

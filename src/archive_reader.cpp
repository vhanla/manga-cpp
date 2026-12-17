#include "archive_reader.hpp"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <cstdio>
#include <variant>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace manga {
namespace {

bool is_image_name(const std::string& name) {
    const std::filesystem::path p(name);
    const std::string ext = [&]() {
        std::string e = p.extension().string();
        for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return e;
    }();
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp";
}

// Natural ordering key: digit runs compare numerically ("page_2" < "page_10").
struct NatKey {
    std::vector<std::variant<long long, std::string>> parts;
    bool operator<(const NatKey& other) const { return parts < other.parts; }
};

NatKey natural_key(const std::string& s) {
    NatKey key;
    std::size_t i = 0;
    while (i < s.size()) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) {
            std::size_t j = i;
            while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
            long long value = 0;
            try {
                value = std::stoll(s.substr(i, j - i));
            } catch (...) {
                value = 0;
            }
            key.parts.emplace_back(value);
            i = j;
        } else {
            std::size_t j = i;
            while (j < s.size() && !std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
            std::string text = s.substr(i, j - i);
            for (char& c : text) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            key.parts.emplace_back(std::move(text));
            i = j;
        }
    }
    return key;
}

void sort_natural(std::vector<std::string>& names) {
    std::vector<std::pair<NatKey, std::string>> keyed;
    keyed.reserve(names.size());
    for (const std::string& name : names) keyed.emplace_back(natural_key(name), name);
    std::sort(keyed.begin(), keyed.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    names.clear();
    for (auto& [key, name] : keyed) names.push_back(std::move(name));
}

std::vector<std::uint8_t> read_whole_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path.string());
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (size > 0 && !in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error("short read: " + path.string());
    }
    return bytes;
}

// One libarchive pass collecting image entry names in encounter order.
std::vector<std::string> scan_archive_entries(const std::filesystem::path& path) {
    archive* ar = archive_read_new();
    if (ar == nullptr) throw std::runtime_error("archive_read_new failed");
    struct Guard {
        archive* a;
        ~Guard() { archive_read_free(a); }
    } guard{ar};
    archive_read_support_format_all(ar);
    archive_read_support_filter_all(ar);
    if (archive_read_open_filename(ar, path.string().c_str(), 10240) != ARCHIVE_OK) {
        throw std::runtime_error("cannot open archive: " + path.string());
    }
    std::vector<std::string> names;
    archive_entry* entry = nullptr;
    while (archive_read_next_header(ar, &entry) == ARCHIVE_OK) {
        const char* pathname = archive_entry_pathname(entry);
        if (pathname != nullptr && archive_entry_filetype(entry) == AE_IFREG &&
            is_image_name(pathname)) {
            names.emplace_back(pathname);
        }
    }
    return names;
}

std::vector<std::uint8_t> extract_archive_entry(const std::filesystem::path& path,
                                                const std::string& wanted) {
    archive* ar = archive_read_new();
    if (ar == nullptr) throw std::runtime_error("archive_read_new failed");
    struct Guard {
        archive* a;
        ~Guard() { archive_read_free(a); }
    } guard{ar};
    archive_read_support_format_all(ar);
    archive_read_support_filter_all(ar);
    if (archive_read_open_filename(ar, path.string().c_str(), 10240) != ARCHIVE_OK) {
        throw std::runtime_error("cannot open archive: " + path.string());
    }
    archive_entry* entry = nullptr;
    while (archive_read_next_header(ar, &entry) == ARCHIVE_OK) {
        const char* pathname = archive_entry_pathname(entry);
        if (pathname == nullptr || wanted != pathname) continue;
        std::vector<std::uint8_t> bytes;
        const std::size_t estimated =
            static_cast<std::size_t>(archive_entry_size(entry));
        if (estimated > 0) bytes.reserve(estimated);
        char buffer[65536];
        la_ssize_t n = 0;
        while ((n = archive_read_data(ar, buffer, sizeof(buffer))) > 0) {
            bytes.insert(bytes.end(), buffer, buffer + n);
        }
        if (n < 0) {
            throw std::runtime_error("archive_read_data failed in " + path.string());
        }
        return bytes;
    }
    throw std::runtime_error("page not found in archive: " + wanted);
}

}  // namespace

bool is_comic_archive_path(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".cbz" || ext == ".cbr" || ext == ".zip" || ext == ".rar" ||
           ext == ".7z";
}

ComicBook::ComicBook(std::filesystem::path source) : source_(std::move(source)) {
    std::error_code ec;
    if (std::filesystem::is_directory(source_, ec)) {
        kind_ = Kind::Folder;
        stem_ = source_.filename().string();
        for (const auto& entry : std::filesystem::recursive_directory_iterator(source_, ec)) {
            if (entry.is_regular_file() && is_image_name(entry.path().string())) {
                entries_.push_back(
                    std::filesystem::relative(entry.path(), source_, ec).string());
            }
        }
        sort_natural(entries_);
    } else if (std::filesystem::is_regular_file(source_, ec)) {
        stem_ = source_.stem().string();
        if (is_comic_archive_path(source_)) {
            kind_ = Kind::Archive;
            entries_ = scan_archive_entries(source_);
            sort_natural(entries_);
        } else if (is_image_name(source_.string())) {
            kind_ = Kind::SingleImage;
            entries_ = {source_.filename().string()};
        } else {
            throw std::runtime_error("unsupported comic source: " + source_.string());
        }
    } else {
        throw std::runtime_error("comic source not found: " + source_.string());
    }
    if (entries_.empty()) {
        throw std::runtime_error("no image pages found in: " + source_.string());
    }
}

std::vector<std::uint8_t> ComicBook::read_page_bytes(std::size_t index) const {
    if (index >= entries_.size()) {
        throw std::out_of_range("ComicBook page index out of range");
    }
    switch (kind_) {
        case Kind::Archive:
            return extract_archive_entry(source_, entries_[index]);
        case Kind::Folder:
            return read_whole_file(source_ / entries_[index]);
        case Kind::SingleImage:
            return read_whole_file(source_);
    }
    throw std::runtime_error("ComicBook: unreachable kind");
}

}  // namespace manga
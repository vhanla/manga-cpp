#pragma once

// Native comic archive reader (libarchive): .cbz/.cbr/.zip/.rar/.7z,
// folders of images, or a single image file - one unified page source.
// Pages are extracted to RAM on demand; nothing touches disk.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace manga {

bool is_comic_archive_path(const std::filesystem::path& path);

class ComicBook {
public:
    enum class Kind { Archive, Folder, SingleImage };

    // Opens and scans the source (throws std::runtime_error on failure:
    // unreadable archive, unsupported type, or no image pages).
    explicit ComicBook(std::filesystem::path source);

    Kind kind() const { return kind_; }
    const std::filesystem::path& source_path() const { return source_; }
    std::string stem() const { return stem_; }
    std::size_t page_count() const { return entries_.size(); }
    const std::string& page_name(std::size_t index) const { return entries_.at(index); }

    // Compressed bytes of page `index` (natural order), held fully in RAM.
    // For archives the file is re-opened per call (thread-safe, no state).
    std::vector<std::uint8_t> read_page_bytes(std::size_t index) const;

private:
    std::filesystem::path source_;
    std::string stem_;
    Kind kind_ = Kind::Archive;
    std::vector<std::string> entries_;  // archive entry names, or relative
                                        // paths for folders, natural-sorted
};

}  // namespace manga
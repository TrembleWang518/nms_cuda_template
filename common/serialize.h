// =============================================================================
// Copyright (C) 2022 Xiaomi EV Company Limited. All rights reserved.
//
// XIAOMI CONFIDENTIAL
//
// Xiaomi EV Company Limited retains all intellectual property and proprietary
// rights in and to this software and related documentation and any
// modifications thereto ("Software"). Any reproduction, disclosure or
// distribution of this Software is strictly prohibited.
//
// Permitted Users may only access, use or edit the Software based on their work
// duties. Permitted Users shall refer to the current employees in Xiaomi EV
// Autonomous Driving Group who have entered into Non-disclosure Agreement with
// Xiaomi, and have been duly authorized to access the Software.
// =============================================================================

#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_SERIALIZE_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_SERIALIZE_H_

#include <cassert>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <vector>

namespace nvinfer1 {
namespace plugin {

template <typename T>
inline void serialize_value(void** buffer, T const& value);

template <typename T>
inline void deserialize_value(void const** buffer, size_t* buffer_size,
                              T* value);

// NOLINTNEXTLINE
namespace {

template <typename T, class Enable = void>
struct Serializer {};

template <typename T>
struct Serializer<T, typename std::enable_if<std::is_arithmetic<T>::value ||
                                             std::is_enum<T>::value ||
                                             std::is_pod<T>::value>::type> {
  static size_t serialized_size(T const&) { return sizeof(T); }
  static void serialize(void** buffer, T const& value) {
    ::memcpy(*buffer, &value, sizeof(T));
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char*&>(*buffer) += sizeof(T);
  }
  static void deserialize(void const** buffer, size_t* buffer_size, T* value) {
    assert(*buffer_size >= sizeof(T));
    ::memcpy(value, *buffer, sizeof(T));
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char const*&>(*buffer) += sizeof(T);
    *buffer_size -= sizeof(T);
  }
};

template <>
struct Serializer<const char*> {
  static size_t serialized_size(const char* value) { return strlen(value) + 1; }
  static void serialize(void** buffer, const char* value) {
    // NOLINTNEXTLINE
    ::strcpy(static_cast<char*>(*buffer), value);
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char*&>(*buffer) += strlen(value) + 1;
  }
  static void deserialize(void const** buffer, size_t* buffer_size,
                          const char** value) {
    *value = static_cast<char const*>(*buffer);
    size_t data_size = strnlen(*value, *buffer_size) + 1;
    assert(*buffer_size >= data_size);
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char const*&>(*buffer) += data_size;
    *buffer_size -= data_size;
  }
};

template <typename T>
struct Serializer<std::vector<T>,
                  typename std::enable_if<std::is_arithmetic<T>::value ||
                                          std::is_enum<T>::value ||
                                          std::is_pod<T>::value>::type> {
  static size_t serialized_size(std::vector<T> const& value) {
    return sizeof(value.size()) + value.size() * sizeof(T);
  }
  static void serialize(void** buffer, std::vector<T> const& value) {
    serialize_value(buffer, value.size());
    size_t nbyte = value.size() * sizeof(T);
    ::memcpy(*buffer, value.data(), nbyte);
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char*&>(*buffer) += nbyte;
  }
  static void deserialize(void const** buffer, size_t* buffer_size,
                          std::vector<T>* value) {
    size_t size = 0;
    deserialize_value(buffer, buffer_size, &size);
    value->resize(size);
    size_t nbyte = value->size() * sizeof(T);
    assert(*buffer_size >= nbyte);
    ::memcpy(value->data(), *buffer, nbyte);
    // NOLINTNEXTLINE (cppcoreguidelines-pro-type-reinterpret-cast)
    reinterpret_cast<char const*&>(*buffer) += nbyte;
    *buffer_size -= nbyte;
  }
};

}  // namespace

template <typename T>
inline size_t serialized_size(T const& value) {
  return Serializer<T>::serialized_size(value);
}

template <typename T>
inline void serialize_value(void** buffer, T const& value) {
  return Serializer<T>::serialize(buffer, value);
}

template <typename T>
inline void deserialize_value(void const** buffer, size_t* buffer_size,
                              T* value) {
  return Serializer<T>::deserialize(buffer, buffer_size, value);
}

}  // namespace plugin
}  // namespace nvinfer1

#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_SERIALIZE_H_

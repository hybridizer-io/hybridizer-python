#pragma once

#include <string>
#include <map>
#include <vector>

std::pair<std::string, std::string> GeneratePTX(std::string cuda, std::map<std::string,std::string> headers,
	const std::vector<std::string>& defines = std::vector<std::string>());
// return info_log/error_log pair
std::pair<std::string, std::string> GenerateModule(std::string ptx, std::string* cubin);

void* MapData(void* source, size_t nbytes);
void UnMapData(void* source);

#include "Runtime/Thing.h"
/*
 * vulkan_adelic_host.c
 * Minimal Headless Vulkan 1.1+ Compute Host for adelic_joint3d.comp
 *
 * Dispatches N_V x N_W workgroups (1 workgroup per (v, w) Adelic fiber slice) on any
 * Vulkan 1.1+ GPU (NVIDIA, AMD, Intel, MoltenVK), reads back the winning (e_joint, u, v, w)
 * per slice, and extracts the global top-16 basins for exact CPU Murphy E scoring.
 *
 * Build on any machine with Vulkan SDK installed:
 *   glslc -O adelic_joint3d.comp -o adelic_joint3d.spv
 *   gcc -O3 vulkan_adelic_host.c -o vulkan_adelic_host -lvulkan -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vulkan/vulkan.h>

#define CHECK_VK(call) do { \
    VkResult err = (call); \
    if (err != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan error %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

typedef struct {
    int32_t v_min, w_min, n_primes_sieve;
    float   alpha_weight;
} PushConsts;

typedef struct {
    float    ad_norm[7];
    float    c0_norm;
    float    log_base_norm;
    float    pad0;
    float    base_l2_w[49];
    uint32_t lock_am[21];
    uint32_t lock_c0m[3];
    uint32_t pad1;
    uint32_t primes[32];
    float    log_p[32];
    uint32_t m_inv[32];
    int32_t  contrib_fixed[32];
    uint32_t r_offsets[33];
} PolyParamsGPU;

typedef struct {
    float   e_joint;
    int32_t u, v, w;
} SliceBest;

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    }
    fprintf(stderr, "No suitable Vulkan memory type found\n"); exit(1);
}

static void create_ssbo(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize size,
                        VkBuffer *buf, VkDeviceMemory *mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    CHECK_VK(vkCreateBuffer(dev, &bci, NULL, buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, *buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = find_mem_type(phys, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
    };
    CHECK_VK(vkAllocateMemory(dev, &mai, NULL, mem));
    CHECK_VK(vkBindBufferMemory(dev, *buf, *mem, 0));
}

static uint32_t *load_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); rewind(f);
    uint32_t *code = malloc(sz);
    if (fread(code, 1, sz, f) != sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_bytes = sz;
    return code;
}

/* Dispatch Adelic-Joint-3D across (n_v x n_w) workgroups on Vulkan compute queue */
void dispatch_adelic_joint3d_vulkan(const char *spv_path, const PolyParamsGPU *poly_in,
                                    const uint32_t *base_u_in, size_t n_base_u,
                                    int v_min, int n_v, int w_min, int n_w,
                                    SliceBest *out_slices) {
    /* 1. Headless Vulkan 1.1 Instance */
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));

    /* 2. Physical Device & Compute Queue Family */
    uint32_t n_dev = 0; CHECK_VK(vkEnumeratePhysicalDevices(inst, &n_dev, NULL));
    if (n_dev == 0) { fprintf(stderr, "No Vulkan GPU found\n"); exit(1); }
    VkPhysicalDevice *devs = malloc(n_dev * sizeof(VkPhysicalDevice));
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &n_dev, devs));
    VkPhysicalDevice phys = devs[0]; free(devs);

    uint32_t n_qf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, NULL);
    VkQueueFamilyProperties *qfp = malloc(n_qf * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, qfp);
    uint32_t q_fam = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { q_fam = i; break; }
    free(qfp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = q_fam, .queueCount = 1, .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &dqci
    };
    VkDevice dev; CHECK_VK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, q_fam, 0, &queue);

    /* 3. Create & Upload SSBOs (bindings 0, 1, 2) */
    size_t n_slices = (size_t)n_v * (size_t)n_w;
    VkBuffer buf_poly, buf_bu, buf_out;
    VkDeviceMemory mem_poly, mem_bu, mem_out;
    create_ssbo(phys, dev, sizeof(PolyParamsGPU), &buf_poly, &mem_poly);
    create_ssbo(phys, dev, n_base_u * sizeof(uint32_t), &buf_bu, &mem_bu);
    create_ssbo(phys, dev, n_slices * sizeof(SliceBest), &buf_out, &mem_out);

    void *ptr = NULL;
    CHECK_VK(vkMapMemory(dev, mem_poly, 0, sizeof(PolyParamsGPU), 0, &ptr));
    memcpy(ptr, poly_in, sizeof(PolyParamsGPU)); vkUnmapMemory(dev, mem_poly);
    CHECK_VK(vkMapMemory(dev, mem_bu, 0, n_base_u * sizeof(uint32_t), 0, &ptr));
    memcpy(ptr, base_u_in, n_base_u * sizeof(uint32_t)); vkUnmapMemory(dev, mem_bu);

    /* 4. Descriptor Set Layout, Pipeline Layout & Compute Pipeline */
    VkDescriptorSetLayoutBinding binds[3];
    for (uint32_t i = 0; i < 3; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = binds
    };
    VkDescriptorSetLayout dsl; CHECK_VK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConsts)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr
    };
    VkPipelineLayout pipe_layout; CHECK_VK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

    size_t spv_bytes = 0; uint32_t *spv_code = load_spv(spv_path, &spv_bytes);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes, .pCode = spv_code
    };
    VkShaderModule mod; CHECK_VK(vkCreateShaderModule(dev, &smci, NULL, &mod)); free(spv_code);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"
        },
        .layout = pipe_layout
    };
    VkPipeline pipe; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    /* 5. Allocate & Update Descriptor Set */
    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps
    };
    VkDescriptorPool dpool; CHECK_VK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl
    };
    VkDescriptorSet dset; CHECK_VK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbis[3] = {
        {buf_poly, 0, sizeof(PolyParamsGPU)},
        {buf_bu,   0, n_base_u * sizeof(uint32_t)},
        {buf_out,  0, n_slices * sizeof(SliceBest)}
    };
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; i++) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[i]
        };
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    /* 6. Record & Submit Compute Dispatch */
    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = q_fam };
    VkCommandPool cpool; CHECK_VK(vkCreateCommandPool(dev, &cmdpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkCommandBuffer cmd; CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK_VK(vkBeginCommandBuffer(cmd, &cbbi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dset, 0, NULL);
    PushConsts pc = { .v_min = v_min, .w_min = w_min, .n_primes_sieve = 32, .alpha_weight = 1.15f };
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts), &pc);
    vkCmdDispatch(cmd, (uint32_t)n_v, (uint32_t)n_w, 1u);
    CHECK_VK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    CHECK_VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CHECK_VK(vkQueueWaitIdle(queue));

    /* 7. Read Back Slice Winners */
    CHECK_VK(vkMapMemory(dev, mem_out, 0, n_slices * sizeof(SliceBest), 0, &ptr));
    memcpy(out_slices, ptr, n_slices * sizeof(SliceBest));
    vkUnmapMemory(dev, mem_out);

    /* Cleanup */
    vkDestroyCommandPool(dev, cpool, NULL); vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipeline(dev, pipe, NULL); vkDestroyShaderModule(dev, mod, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL); vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyBuffer(dev, buf_poly, NULL); vkFreeMemory(dev, mem_poly, NULL);
    vkDestroyBuffer(dev, buf_bu, NULL);   vkFreeMemory(dev, mem_bu, NULL);
    vkDestroyBuffer(dev, buf_out, NULL);  vkFreeMemory(dev, mem_out, NULL);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
}

int main(void) {
    printf("Vulkan Adelic-Joint-3D Compute Host ready.\n");
    printf("Link dispatch_adelic_joint3d_vulkan() with Stage-1 polynomial cache from gnfs_sota_tournament.c.\n");
    return 0;
}
